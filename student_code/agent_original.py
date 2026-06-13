import random
from student_code.occupancy_grid import OccupancyGrid

# Action Constants
NORTH = "NORTH"
SOUTH = "SOUTH"
EAST = "EAST"
WEST = "WEST"
MOVE = "MOVE"
CHECK_MAP = "CHECK_MAP"

class SingleAgent:
    """
    The SingleAgent class is the brain of the robot in a Discrete Grid World.
    
    Your task is to implement the 'step' method to:
    1. Mapping: Update the OccupancyGrid based on sensor data.
    2. Exploration: Decide where to move next to discover the entire map.
    """
    
    def __init__(self, agent_id, shared_map, start_pos=(2,2)):
        """
        Args:
            agent_id (int): Unique ID for the agent (useful for multi-agent).
            shared_map (OccupancyGrid): Reference to the global map object.
            start_pos (tuple): Starting (x, y) coordinates.
        """
        self.agent_id = agent_id
        self.shared_map = shared_map
        self.start_pos = start_pos
        self.max_sensor_range = 5 # Meters (Grid cells)
        
        # TODO: Initialize any state variables you need here.
        # Example: self.path = [] 
        # Example: self.state = "EXPLORING"

    def step(self, observation):
        """
        The main decision loop. Called by the simulation every step.
        
        Args:
            observation (dict):
                - 'x' (int): Current robot X coordinate.
                - 'y' (int): Current robot Y coordinate.
                - 'direction' (int): Current facing direction (0:N, 1:E, 2:S, 3:W).
                - 'sensor_distance' (int): Distance to the nearest obstacle (1-5).
                                           WARNING: Sensor has %20 noise and %10 failure rate!
                                           That is - sometimes it lies ± 1m or returns max range.
        
        Returns:
            action (str): One of the following strings:
                - "NORTH", "SOUTH", "EAST", "WEST":  - "NORTH", "SOUTH", "EAST", "WEST": Turn to face this direction.
                - "MOVE": Move 1 step forward in current direction.
                - "CHECK_MAP": End simulation and ask for a score (Cost: 20 points if map is not fully covered).
        """
        
        # 1. EXTRACT DATA
        # ---------------------------------------------------------------------
        curr_x = observation['x']
        curr_y = observation['y']
        curr_dir = observation['direction']
        dist = observation['sensor_distance']
        
        # 2. MAPPING (SLAM)
        # ---------------------------------------------------------------------
        # TODO: Update the self.shared_map based on the sensor reading.
        #
        # HELPER FUNCTIONS TO USE:
        # self.shared_map.update_cell(x, y, state, delta)
        #   - x, y: Grid coordinates to update.
        #   - state: 'free' or 'occupied'.
        #   - delta: Confidence amount (e.g., 0.3).
        #
        # LOGIC HINT:
        # - The sensor looks in 'curr_dir' for 'dist' steps.
        # - All cells BEFORE 'dist' are likely 'free'.
        # - The cell AT 'dist' is likely 'occupied' (unless dist == max_range).
        # - You need to calculate the coordinates of these cells relative to curr_x, curr_y.
        
        self.update_map(curr_x, curr_y, curr_dir, dist)

        
        # 3. DECISION MAKING (NAVIGATION)
        # ---------------------------------------------------------------------
        # TODO: Decide which direction to move next.
        #
        # STRATEGY HINT (Frontier Exploration):
        # 1. Identify "Frontiers": Cells that are 'Unknown' 
        # 2. Chose a path plan according to frontier exploration strategy that minimizes number of moves
        # 3. Move towards the first frontier in the path plan.
        # 4. If no frontiers are left, return "CHECK_MAP".
        
        # Fallback: Random Walk (Delete this when you implement logic)
        return random.choice([NORTH, SOUTH, EAST, WEST, MOVE])

    def update_map(self, x, y, direction, distance):
        """
        TODO: Implement the logic to update the occupancy grid.
        This is a helper method to keep your step() function clean.
        """
        pass

    def render_custom_visualization(self, ax):
        """
        Optional: Use this to draw debugging info on the map (Right panel).
        This is called automatically by the simulation loop.
        
        Args:
            ax: The Matplotlib Axis object to draw on.
        
        Example:
            if hasattr(self, 'my_target'):
                ax.plot([self.my_target[0]], [self.my_target[1]], 'rx')
        """
        pass