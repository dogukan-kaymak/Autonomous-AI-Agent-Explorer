import sys
import os
import numpy as np
import random
from environment.core import MultiAgentEnv
from student_code.occupancy_grid import OccupancyGrid # Using the student's grid structure for the shared map
from student_code.agent import SingleAgent

# Default Settings
DEFAULT_WIDTH = 20
DEFAULT_HEIGHT = 20
WORLDS_DIR = "worlds"

def ensure_worlds_dir():
    if not os.path.exists(WORLDS_DIR):
        os.makedirs(WORLDS_DIR)

def load_map(filename):
    """Loads a .npy map file."""
  
    print(f"Current working directory: {os.getcwd()}")
    if not os.path.exists(filename):
        print(f"Error: Map file '{filename}' not found.")
        return None
    try:
        grid = np.load(filename)
        print(f"Loaded map from {filename} with shape {grid.shape}")
        return grid
    except Exception as e:
        print(f"Failed to load map: {e}")
        return None

def generate_random_map(width, height):
    """Generates a map with random obstacles, keeping the start area clear."""
    grid = np.zeros((height, width), dtype=int)
    # Add borders
    grid[:, 0] = 1
    grid[:, -1] = 1
    grid[0, :] = 1
    grid[-1, :] = 1
    
    # Random obstacles (density 15%)
    num_cells = width * height
    num_obstacles = int(num_cells * 0.15)
    
    for _ in range(num_obstacles):
        r = random.randint(1, height-2)
        c = random.randint(1, width-2)
        # Keep (2,2) and neighbors safe for spawn
        if not (1 <= r <= 3 and 1 <= c <= 3):
            grid[r, c] = 1
            
    print("Generated random map.")
    return grid

def main():
    ensure_worlds_dir()
    
    # 1. Determine Map Logic
    map_data = None
    
    if len(sys.argv) > 1:
        map_filename = sys.argv[1]
        map_data = load_map(map_filename)
    
    if map_data is None:
        # Fallback to random map
        map_data = generate_random_map(DEFAULT_WIDTH, DEFAULT_HEIGHT)

    # 2. Setup Environment
    height, width = map_data.shape
    
    # Create the Shared Map (Empty memory for robots)
    shared_map = OccupancyGrid(width, height)
    
    # Create Agents
    agents = [
        SingleAgent(agent_id=0, shared_map=shared_map, start_pos=(2,2))
    ]

    # Initialize Env with the specific map data
    env = MultiAgentEnv(agents, map_data=map_data)
    env.run()

if __name__ == "__main__":
    main()