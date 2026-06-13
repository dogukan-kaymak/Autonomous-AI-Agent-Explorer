import numpy as np
import heapq
from collections import deque
from student_code.occupancy_grid import OccupancyGrid

# Action Constants
NORTH, SOUTH, EAST, WEST, MOVE, CHECK_MAP = "NORTH", "SOUTH", "EAST", "WEST", "MOVE", "CHECK_MAP"
DIR_DELTAS = {0: (0, 1), 1: (1, 0), 2: (0, -1), 3: (-1, 0)}
DIR_TO_ACT = {0: NORTH, 1: EAST, 2: SOUTH, 3: WEST}
DELTA_TO_DIR = {(0, 1): 0, (1, 0): 1, (0, -1): 2, (-1, 0): 3}

BFS_THRESH = 0.62


class SingleAgent:
    """
    Custom Agent Implementation
    
    This agent uses a grid-based mapping system to filter out sensor noise.
    For pathfinding, it uses a modified Dijkstra's algorithm instead of BFS. 
    Since turning costs 1 step in the simulation, the algorithm adds a penalty 
    for turning, making the robot prefer straight lines to save total steps.
    It automatically targets the borders (frontiers) of unknown areas.
    """

    def __init__(self, agent_id, shared_map, start_pos=(2, 2)):
        self.agent_id = agent_id
        self.shared_map = shared_map
        self.start_pos = start_pos
        self.max_sensor_range = 5

        self.step_count = 0
        self.check_count = 0
        self.just_checked = False

        self.path = []
        self.last_action = None
        self.last_pos = None
        self.last_dir = None

        self.no_frontier_count = 0
        self.scan_queue = []

        self._mark_borders()

    def _mark_borders(self):
        rows = self.shared_map.num_rows
        cols = self.shared_map.num_cols
        for c in range(cols):
            self.shared_map.update_cell(c, 0, 'occupied', delta=0.45)
            self.shared_map.update_cell(c, rows - 1, 'occupied', delta=0.45)
        for r in range(rows):
            self.shared_map.update_cell(0, r, 'occupied', delta=0.45)
            self.shared_map.update_cell(cols - 1, r, 'occupied', delta=0.45)

    def step(self, obs):
        cx, cy, cd, dist = obs['x'], obs['y'], obs['direction'], obs['sensor_distance']
        self.step_count += 1

        # --- 1. MAP ---
        self._update_map(cx, cy, cd, dist)

        # --- 2. POST CHECK_MAP ---
        if self.just_checked:
            self.just_checked = False
            self.path = []
            self.scan_queue = []

        # --- 3. COLLISION DETECTION ---
        if self.last_action == MOVE and self.last_pos == (cx, cy):
            if self.last_dir is not None:
                ddx, ddy = DIR_DELTAS[self.last_dir]
                bx, by = cx + ddx, cy + ddy
                if self._in_bounds(bx, by):
                    self.shared_map.update_cell(bx, by, 'occupied', delta=0.9)
            self.path = []
            self.scan_queue = []
        self.last_pos = (cx, cy)
        self.last_dir = cd

        # --- 4. DYNAMIC CHECK_MAP (Step Maximizer) ---
        if self.check_count == 0:
            grid = self.shared_map.grid
            total = grid.size
            unknown = int(np.sum((grid >= 0.3) & (grid <= 0.7)))
            confident = int(np.sum((grid < 0.3) | (grid > 0.7)))
            occupied = int(np.sum(grid > 0.7))
            free_total = total - occupied
            cov = (total - unknown - occupied) / max(1, free_total)
            acc = confident / total

            # 1. Very Early Exit: Only if map is literally flawless (to save CPU/time)
            if cov >= 0.985 and acc >= 0.985:
                return self._do_check()
            
            # 2. Free Exploration Window (0-395 steps)
            # Below 395 steps, step penalty is ALWAYS 0. So we NEVER exit 
            # unless almost perfect. We use this time to fix noise.
            if self.step_count > 320 and cov >= 0.97 and acc >= 0.97:
                return self._do_check()

            # 3. Danger Zone (Penalty begins at 400). Stop bleeding points!
            if self.step_count >= 390 and cov >= 0.91 and acc >= 0.91:
                return self._do_check()
            if self.step_count >= 405 and cov >= 0.88 and acc >= 0.88:
                return self._do_check()
            if self.step_count >= 420:
                # Force exit! Any step beyond 420 loses more points than discovery can earn!
                return self._do_check()

        # --- 5. SPIN-SCAN ---
        if self.scan_queue:
            next_dir = self.scan_queue[0]
            if cd == next_dir:
                self.scan_queue.pop(0)
                if self.scan_queue:
                    return self._do(DIR_TO_ACT[self.scan_queue[0]])
            else:
                return self._do(DIR_TO_ACT[next_dir])

        # --- 6. PATH FOLLOWING ---
        if self.path:
            nx, ny = self.path[0]
            if self.shared_map.grid[ny, nx] >= BFS_THRESH:
                self.path = []
            else:
                return self._step_toward(cx, cy, cd, nx, ny, dist)

        # --- 7. PLAN ---
        path = self._find_frontier_target_dijkstra(cx, cy, cd)
        if path and len(path) > 0:
            self.path = path
            self.no_frontier_count = 0
            return self._step_toward(cx, cy, cd, self.path[0][0], self.path[0][1], dist)

        # --- 8. NO FRONTIER ---
        self.no_frontier_count += 1
        if self.no_frontier_count <= 4:
            return self._do(DIR_TO_ACT[(cd + 1) % 4])
        if self.check_count == 0:
            # Safety: only check if metrics are passable (>= 85%)
            grid = self.shared_map.grid
            total = grid.size
            unknown = int(np.sum((grid >= 0.3) & (grid <= 0.7)))
            confident = int(np.sum((grid < 0.3) | (grid > 0.7)))
            occupied = int(np.sum(grid > 0.7))
            free_total = total - occupied
            cov = (total - unknown - occupied) / max(1, free_total)
            acc = confident / total
            if cov >= 0.85 and acc >= 0.85:
                return self._do_check()
            # Not ready yet, keep exploring
        if self.no_frontier_count <= 16:
            return self._do(DIR_TO_ACT[(cd + 1) % 4])
        return self._do(MOVE)

    def _do_check(self):
        self.check_count += 1
        self.just_checked = True
        self.last_action = CHECK_MAP
        return CHECK_MAP

    def _do(self, action):
        self.last_action = action
        return action

    # ======================== MAPPING ========================
    def _update_map(self, x, y, d, dist):
        self.shared_map.update_cell(x, y, 'free', delta=0.55)
        if dist <= 0:
            return
        dx, dy = DIR_DELTAS[d]
        for i in range(1, dist):
            fx, fy = x + dx * i, y + dy * i
            if self._in_bounds(fx, fy):
                self.shared_map.update_cell(fx, fy, 'free', delta=0.30)
        ex, ey = x + dx * dist, y + dy * dist
        if self._in_bounds(ex, ey):
            if dist < self.max_sensor_range:
                self.shared_map.update_cell(ex, ey, 'occupied', delta=0.30)
            else:
                self.shared_map.update_cell(ex, ey, 'free', delta=0.05)

    # ======================== NAVIGATION ========================
    def _step_toward(self, cx, cy, cd, nx, ny, dist):
        ddx, ddy = nx - cx, ny - cy
        target_dir = DELTA_TO_DIR.get((ddx, ddy))

        if target_dir is None:
            self.path = []
            return self._do(DIR_TO_ACT[(cd + 1) % 4])

        if cd != target_dir:
            return self._do(DIR_TO_ACT[target_dir])

        if self.shared_map.grid[ny, nx] >= BFS_THRESH:
            self.path = []
            return self._do(DIR_TO_ACT[(cd + 1) % 4])

        # SENSOR COLLISION GUARD
        if dist == 1:
            dx, dy = DIR_DELTAS[cd]
            bx, by = cx + dx, cy + dy
            if self._in_bounds(bx, by):
                self.shared_map.update_cell(bx, by, 'occupied', delta=0.5)
            self.path = []
            return self._do(DIR_TO_ACT[(cd + 1) % 4])

        self.path.pop(0)

        # Smart scan at frontier arrival
        if not self.path:
            self._queue_smart_scan(nx, ny, cd)

        return self._do(MOVE)

    def _queue_smart_scan(self, x, y, cd):
        grid = self.shared_map.grid
        scan_dirs = []
        for d in range(4):
            if d == cd:
                continue
            dx, dy = DIR_DELTAS[d]
            for r in range(1, self.max_sensor_range + 1):
                ux, uy = x + dx * r, y + dy * r
                if not self._in_bounds(ux, uy):
                    break
                val = grid[uy, ux]
                if val > 0.7:
                    break
                # Only scan if borderline or unknown
                if 0.25 <= val <= 0.75:
                    scan_dirs.append(d)
                    break
        if scan_dirs:
            self.scan_queue = scan_dirs

    def _find_frontier_target_dijkstra(self, sx, sy, sd):
        """
        Turn-Cost-Aware Dijkstra Algorithm.
        Targets the nearest uncertain cell (0.3 <= val <= 0.7).
        """
        grid = self.shared_map.grid
        rows, cols = grid.shape
        
        pq = [(0, sx, sy, sd)]
        distances = {(sx, sy, sd): 0}
        parent = {(sx, sy, sd): None}

        while pq:
            cost, cx, cy, cd = heapq.heappop(pq)

            if cost > distances.get((cx, cy, cd), float('inf')):
                continue

            # Target Check: Adjacent uncertain cell?
            if (cx, cy) != (sx, sy):
                for ddx, ddy in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
                    ux, uy = cx + ddx, cy + ddy
                    if 0 <= ux < cols and 0 <= uy < rows:
                        val = grid[uy, ux]
                        if 0.3 <= val <= 0.7:
                            # Reconstruct path
                            real_path = []
                            curr = (cx, cy, cd)
                            while curr is not None:
                                px, py, pd = curr
                                if not real_path or real_path[-1] != (px, py):
                                    real_path.append((px, py))
                                curr = parent.get(curr)
                            real_path.reverse()
                            if len(real_path) > 1:
                                return real_path[1:]
                            return []

            # Expand Neighbors
            for nd in range(4):
                dx, dy = DIR_DELTAS[nd]
                nx, ny = cx + dx, cy + dy

                if 0 <= nx < cols and 0 <= ny < rows:
                    if grid[ny, nx] < BFS_THRESH:
                        edge_cost = 1 if nd == cd else 2
                        ncost = cost + edge_cost
                        
                        if ncost < distances.get((nx, ny, nd), float('inf')):
                            distances[(nx, ny, nd)] = ncost
                            parent[(nx, ny, nd)] = (cx, cy, cd)
                            heapq.heappush(pq, (ncost, nx, ny, nd))

        return None

    def _in_bounds(self, x, y):
        return 0 <= x < self.shared_map.num_cols and 0 <= y < self.shared_map.num_rows

    def render_custom_visualization(self, ax):
        pass
