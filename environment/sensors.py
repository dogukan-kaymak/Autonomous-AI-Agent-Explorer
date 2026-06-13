import numpy as np
import random
from environment.physics import DIR_NORTH, DIR_EAST, DIR_SOUTH, DIR_WEST

class DiscreteSensor:
    """
    Simulates a noisy 1D distance sensor (like an ultrasonic sensor or LiDAR ray).
    
    Key Characteristics:
    1. Discrete Range: Returns integer distances (e.g., 1m, 2m, 3m).
    2. Limited Range: Can only see up to 'max_range' (default 5m).
    3. Noise Model: The sensor is NOT perfect. It has specific failure modes you must handle.
    """

    def __init__(self, grid_world, max_range=5):
        """
        Args:
            grid_world: Reference to the simulation's ground truth map.
            max_range (int): The maximum distance the sensor can measure (default: 5 cells).
                             If an obstacle is further than this, the sensor returns max_range.
        """
        self.grid_world = grid_world
        self.max_range = max_range 

    def get_reading(self, robot_x, robot_y, direction):
        """
        Simulates taking a measurement in the robot's current facing direction.
        
        The process involves two steps:
        1. Raycasting: Calculates the *true* distance to the nearest wall in the grid.
        2. Noise Injection: Corrupts the true distance based on a probabilistic model.
        
        Noise Model Specifications (Critical for Mapping Logic):
        - if the object is 1m away, no noise is added, 1m is always returned. Otherwise:
            - 70% Chance: Accurate reading.
            - 20% Chance: Noisy reading (+/- 1 meter error).
            - 10% Chance: Sensor Failure (returns max_range, regardless of actual wall).
        
        Args:
            robot_x (int): Robot's X grid coordinate.
            robot_y (int): Robot's Y grid coordinate.
            direction (int): Facing direction (NORTH, EAST, SOUTH, or WEST).
            
        Returns:
            int: The measured distance (clamped between 1 and max_range).
        """
        # 1. Calculate True Distance via Raycasting
        # We mathematically "walk" along the grid in the facing direction
        # until we hit a wall (1) or the map boundary.
        dx, dy = 0, 0
        if direction == DIR_NORTH: dy = 1
        elif direction == DIR_EAST: dx = 1
        elif direction == DIR_SOUTH: dy = -1
        elif direction == DIR_WEST: dx = -1

        true_distance = self.max_range
        
        # Scan grid cells 1 by 1
        for dist in range(1, self.max_range + 1):
            cx = robot_x + dx * dist
            cy = robot_y + dy * dist
            
            # Check boundaries (Map edges count as obstacles)
            if not (0 <= cx < self.grid_world.num_cols and 0 <= cy < self.grid_world.num_rows):
                true_distance = dist
                break
            
            # Check for obstacle in the Ground Truth grid
            if self.grid_world.grid[cy, cx] == 1:
                true_distance = dist
                break
        
        # 2. Apply Noise Model
        # This simulates real-world sensor imperfections.
        reading = true_distance
        if true_distance == 1:
            return 1  # Perfect reading at 1m, no noise.
        
        rand_val = random.random()
        if rand_val < 0.10: 
            # 10% Chance: FALSE POSITIVE / MAX RANGE
            # The sensor fails to detect the echo and returns the maximum possible value.
            # Your mapping logic needs to be robust against these random "clear path" readings.
            reading = self.max_range
            
        elif rand_val < 0.30:
            # 20% Chance: MEASUREMENT NOISE
            # The sensor is slightly off, returning a value +/- 1 meter from reality.
            # Example: True distance is 3m, sensor might say 2m or 4m.
            # A Bayesian update approach (Probabilistic Mapping) helps average this out.
            error = random.choice([-1, 1])
            reading = true_distance + error
            
        else:
            # 70% Chance: PERFECT READING
            reading = true_distance

        # Ensure the reading is physically valid (cannot be < 1 or > max_range)
        return max(1, min(self.max_range, reading))