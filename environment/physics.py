import numpy as np

# Direction Constants
DIR_NORTH = 0
DIR_EAST = 1
DIR_SOUTH = 2
DIR_WEST = 3

# Action Constants
ACTION_MOVE = "MOVE"

class GridWorld:
    def __init__(self, width, height):
        self.width = width
        self.height = height
        self.num_cols = width
        self.num_rows = height
        self.grid = np.zeros((height, width), dtype=int)

    def add_obstacle(self, x, y):
        if 0 <= x < self.width and 0 <= y < self.height:
            self.grid[y, x] = 1

class DiscretePhysics:
    def __init__(self, start_x, start_y, grid_world):
        self.x = start_x
        self.y = start_y
        self.direction = DIR_NORTH 
        self.grid_world = grid_world

    def move(self, action):
        """
        Handles the new 5-Action Logic:
        - "NORTH", "SOUTH", "EAST", "WEST": Change Facing Direction (No movement).
        - "MOVE": Move 1 step in the current facing direction.
        
        Returns: (success, moved)
        """
        # 1. Handle Heading Changes
        if action == "NORTH":
            self.direction = DIR_NORTH
            return True, False
        elif action == "EAST":
            self.direction = DIR_EAST
            return True, False
        elif action == "SOUTH":
            self.direction = DIR_SOUTH
            return True, False
        elif action == "WEST":
            self.direction = DIR_WEST
            return True, False

        # 2. Handle Movement
        elif action == ACTION_MOVE:
            dx, dy = 0, 0
            if self.direction == DIR_NORTH: dy = 1
            elif self.direction == DIR_EAST: dx = 1
            elif self.direction == DIR_SOUTH: dy = -1
            elif self.direction == DIR_WEST: dx = -1
            
            new_x = self.x + dx
            new_y = self.y + dy

            # Check Bounds
            if not (0 <= new_x < self.grid_world.width and 0 <= new_y < self.grid_world.height):
                return False, False # Edge hit

            # Check Obstacles
            if self.grid_world.grid[new_y, new_x] == 1:
                return False, False # Wall hit

            self.x = new_x
            self.y = new_y
            return True, True # Moved

        return False, False