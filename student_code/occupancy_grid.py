import numpy as np
import matplotlib.pyplot as plt

class OccupancyGrid:
    """
    Represents the environment as a 2D grid map.
    Each cell in the grid stores the 'probability' (between 0.0 and 1.0)
    of that cell being occupied by an obstacle.
    
    This class handles the raw data storage and probability updates.
    """

    def __init__(self, width, height, grid_size=1.0):
        """
        Initializes the occupancy grid.
        
        Args:
            width (float): World width in meters.
            height (float): World height in meters.
            grid_size (float): The size of each cell in meters (e.g., 0.5m).
        """
        self.width = width
        self.height = height
        self.grid_size = grid_size
        
        # Calculate the number of rows and columns based on world size
        self.num_cols = int(self.width / self.grid_size)
        self.num_rows = int(self.height / self.grid_size)
        
        # --- GRID INITIALIZATION ---
        # We initialize the grid with 0.5.
        # 0.5 represents maximum uncertainty (Unknown). 
        # The robot assumes a 50/50 chance of any cell being a wall until it sees otherwise.
        #
        # Value Meanings:
        # 0.5 -> Unknown (Gray)
        # 0.0 -> Definitely Free (White)
        # 1.0 -> Definitely Occupied (Black/Blue)
        self.grid = np.full((self.num_rows, self.num_cols), 0.5, dtype=float)

    def update_cell(self, col, row, state, delta=0.2):
        """
        Updates the probability of a specific cell based on new sensor evidence.
        This is a simplified implementation of a Binary Bayes Filter.
        
        Args:
            col (int): The column index (x) of the cell.
            row (int): The row index (y) of the cell.
            state (str): The evidence from the sensor ('occupied' or 'free').
            delta (float): How much confidence to add/subtract (e.g., 0.2 means 20% confidence).
        """
        # 1. Boundary Check: Ignore updates outside the map
        if not (0 <= col < self.num_cols and 0 <= row < self.num_rows): 
            return
        
        current_val = self.grid[row, col]
        
        # 2. Probability Update
        if state == 'occupied':
            # If sensor sees an obstacle here, increase probability.
            # We use min() to ensure the value never exceeds 1.0.
            self.grid[row, col] = min(1.0, current_val + delta)
            
        elif state == 'free':
            # If sensor sees empty space here, decrease probability.
            # We use max() to ensure the value never drops below 0.0.
            # Note: We often use a slightly higher delta for 'free' to clear dynamic obstacles faster.
            self.grid[row, col] = max(0.0, current_val - delta)

    def mark_line_free(self, x0, y0, x1, y1, delta=0.2):
        """
        Helper method to clear a line of cells between two points.
        Useful for simulating the "ray" of a sensor (the space between the robot and the wall is empty).
        
        Args:
            x0, y0: Start coordinates (e.g., robot position) in meters.
            x1, y1: End coordinates (e.g., obstacle position) in meters.
            delta: The amount to decrease probability by.
        """
        # Bresenham-like ray tracing logic would go here (already implemented in provided code).
        # (This iterates through grid cells along the vector and calls update_cell(..., state='free') for each).
        dx, dy = x1 - x0, y1 - y0
        dist = np.hypot(dx, dy)
        steps = int(dist / (self.grid_size / 2)) + 1
        if steps == 0: return

        visited = set()
        for i in range(steps + 1):
            t = i / steps
            cx, cy = x0 + t * dx, y0 + t * dy
            grid_col, grid_row = int(cx // self.grid_size), int(cy // self.grid_size)
            
            if (grid_row, grid_col) not in visited:
                self.update_cell(grid_col, grid_row, 'free', delta)
                visited.add((grid_row, grid_col))