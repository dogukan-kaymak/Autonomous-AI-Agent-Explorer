import time
import os
import matplotlib.pyplot as plt
import numpy as np
from environment.physics import GridWorld, DiscretePhysics, DIR_NORTH, DIR_EAST, DIR_SOUTH, DIR_WEST
from environment.sensors import DiscreteSensor

# Helper for Logging
DIR_NAMES = ["NORTH", "EAST", "SOUTH", "WEST"]

class MultiAgentEnv:
    def __init__(self, agents, map_data, max_steps=1000):
        self.height, self.width = map_data.shape
        self.max_steps = max_steps
        
        self.grid_world = GridWorld(self.width, self.height)
        self.grid_world.grid = map_data
        
        self.agents = agents
        self.physics_engines = []
        self.sensors = []
        self.last_readings = []
        
        for i, agent in enumerate(agents):
            sx, sy = getattr(agent, 'start_pos', (2, 2))
            phys = DiscretePhysics(sx, sy, self.grid_world)
            self.physics_engines.append(phys)
            self.sensors.append(DiscreteSensor(self.grid_world))
            self.last_readings.append(0)

        self.step_count = 0
        self.running = True
        self.start_time = time.time()
        self.accumulated_penalties = 0
        
        plt.ion()
        self.fig, (self.ax_world, self.ax_map) = plt.subplots(1, 2, figsize=(14, 6))
        self.fig.canvas.mpl_connect('key_press_event', self.on_key_press)
        self.setup_viz()

    def on_key_press(self, event):
        if event.key == 'q':
            print("\n>>> Quit requested.")
            self.running = False
        elif event.key == 's':
            self.save_map()

    def save_map(self):
        if not os.path.exists("worlds"):
            os.makedirs("worlds")
        filename = os.path.join("worlds", "last_saved_world.npy")
        np.save(filename, self.grid_world.grid)
        print(f"\n>>> Map saved to {filename}")

    def run(self):
        print(f"--- Simulation Started ---")
        print("Controls: 's' to save map, 'q' to quit.")
        self.update_viz()
        plt.pause(0.5)
        
        while self.running and self.step_count < self.max_steps:
            self.step()
            self.step_count += 1
        
        self.calculate_score()
        plt.ioff()
        plt.show()

    def step(self):
        for i, agent in enumerate(self.agents):
            phys = self.physics_engines[i]
            sensor = self.sensors[i]

            dist = sensor.get_reading(phys.x, phys.y, phys.direction)
            self.last_readings[i] = dist
            
            obs = {
                'x': phys.x, 'y': phys.y,
                'direction': phys.direction, 'sensor_distance': dist
            }

            action = agent.step(obs)


            dir_str = DIR_NAMES[phys.direction]
            print(f"Step: {self.step_count:03d} | Pos: ({phys.x},{phys.y}) | Dir: {dir_str} | Sens: {dist} | Act: {action}")

            self.update_viz()
            plt.pause(0.01)

            if action == "CHECK_MAP":
                self.handle_map_check(i)
                if not self.running: return 
                continue 

            success, moved = phys.move(action)
            if not success and moved is False and action == "MOVE": 
                # Only penalize if they tried to MOVE and failed (Collision)
                # Turning in place (success=True, moved=False) is NOT a collision. 
                self.accumulated_penalties += 5
                print(f"   [COLLISION] Agent {i} hit obstacle/wall @ ({phys.x}, {phys.y})! Penalty +5")

    def handle_map_check(self, agent_idx):
        print(f"\n>>> Agent {agent_idx} requested MAP CHECK...")
        acc, cov = self.evaluate_map_metrics()
        
        if acc >= 0.85 and cov >= 0.85:
            print(f"*** SUCCESS! Map Verified (Acc: {acc*100:.1f}%, Cov: {cov*100:.1f}%) ***")
            self.running = False
        else:
            print(f"XXX FAILURE! Map Incomplete (Acc: {acc*100:.1f}%, Cov: {cov*100:.1f}%)")
            print(">>> Penalty +20 applied. Simulation Continuing...")
            self.accumulated_penalties += 20

    def evaluate_map_metrics(self):
        truth = self.grid_world.grid
        student = self.agents[0].shared_map.grid
        rows, cols = truth.shape
        total_cells = rows * cols
        correct, unknowns, obstacles = 0, 0,0
        
        for r in range(rows):
            for c in range(cols):
                if truth[r, c] == 1:
                    is_obs = True
                    obstacles += 1
                else:
                    is_obs = False
                val = student[r, c]
                student_obs = (val > 0.7)
                student_free = (val < 0.3)
                student_unknown = (0.3 <= val <= 0.7)
                
                if student_unknown: unknowns += 1
                elif (is_obs and student_obs) or (not is_obs and student_free):
                    correct += 1
                    
        acc = correct / total_cells 
        cov = (total_cells - unknowns - obstacles) / (total_cells - obstacles) 
        return acc, cov

    def calculate_score(self):
        duration = time.time() - self.start_time
        accuracy, coverage = self.evaluate_map_metrics()
        
        base_score = 100 * (accuracy * coverage)
        step_penalty = max(0, self.step_count - 400) * 0.1 
        time_penalty = duration * 0.2                      
        event_penalty = self.accumulated_penalties         
        final_score = base_score - step_penalty - time_penalty - event_penalty
        
        print(f"\n=== FINAL EVALUATION ===")
        print(f"Status:       {'Success' if not self.running else 'Timeout/Quit'}")
        print(f"Map Coverage: {coverage*100:.1f}%")
        print(f"Map Accuracy: {accuracy*100:.1f}%")
        print(f"------------------------")
        print(f"Base Score:    {base_score:.1f}")
        print(f"Step Penalty: -{step_penalty:.1f} ({self.step_count} steps)")
        print(f"Time Penalty: -{time_penalty:.1f} ({duration:.1f}s)")
        print(f"Event Penalty:-{event_penalty:.1f} (Collisions/BadChecks)")
        print(f"------------------------")
        print(f"FINAL SCORE:  {final_score:.2f} / 100")

    def setup_viz(self):
        self.ax_world.set_title("Ground Truth (Press 's' to save)")
        self.ax_world.imshow(self.grid_world.grid, cmap="Greys", origin='lower')
        self.agent_plots, self.sensor_lines = [], []
        colors = ['red', 'cyan', 'orange']
        
        for i in range(len(self.agents)):
            c = colors[i % len(colors)]
            p, = self.ax_world.plot([], [], 'o', color=c, markersize=8)
            l, = self.ax_world.plot([], [], '-', color=c, linewidth=1, alpha=0.5)
            self.agent_plots.append(p)
            self.sensor_lines.append(l)

        # !!! RENAMED TITLE !!!
        self.ax_map.set_title("Agent Map (Agent Visualization)")
        self.shared_map_img = self.ax_map.imshow(
            self.agents[0].shared_map.grid, cmap="Blues", vmin=0, vmax=1, origin='lower'
        )

    def update_viz(self):
        for i, phys in enumerate(self.physics_engines):
            self.agent_plots[i].set_data([phys.x], [phys.y])
            dist = self.last_readings[i]
            dx, dy = 0, 0
            if phys.direction == DIR_NORTH: dy = 1
            elif phys.direction == DIR_EAST: dx = 1
            elif phys.direction == DIR_SOUTH: dy = -1
            elif phys.direction == DIR_WEST: dx = -1
            self.sensor_lines[i].set_data([phys.x, phys.x + dx*dist], [phys.y, phys.y + dy*dist])

        self.shared_map_img.set_data(self.agents[0].shared_map.grid)
        
        for agent in self.agents:
            if hasattr(agent, 'render_custom_visualization'):
                agent.render_custom_visualization(self.ax_map)
