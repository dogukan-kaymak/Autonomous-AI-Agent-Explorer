"""Headless runner: no GUI, fast iteration."""
import os, sys, time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
_orig_pause = plt.pause
_orig_show = plt.show
plt.pause = lambda x: None
plt.show = lambda *a, **k: None

from environment.core import MultiAgentEnv
from student_code.occupancy_grid import OccupancyGrid
from student_code.agent import SingleAgent

def run_headless(map_file):
    map_data = np.load(map_file)
    print(f"Loaded {map_file}, shape={map_data.shape}")
    h, w = map_data.shape
    shared_map = OccupancyGrid(w, h)
    agents = [SingleAgent(agent_id=0, shared_map=shared_map, start_pos=(2,2))]
    env = MultiAgentEnv(agents, map_data=map_data)

    t0 = time.time()
    while env.running and env.step_count < env.max_steps:
        for i, agent in enumerate(env.agents):
            phys = env.physics_engines[i]
            sensor = env.sensors[i]
            dist = sensor.get_reading(phys.x, phys.y, phys.direction)
            env.last_readings[i] = dist
            obs = {'x': phys.x, 'y': phys.y, 'direction': phys.direction, 'sensor_distance': dist}
            action = agent.step(obs)
            if action == "CHECK_MAP":
                env.handle_map_check(i)
                if not env.running: break
                continue
            success, moved = phys.move(action)
            if not success and moved is False and action == "MOVE":
                env.accumulated_penalties += 5
        env.step_count += 1

    elapsed = time.time() - t0
    env.start_time = time.time() - elapsed  # fix timing
    env.calculate_score()

if __name__ == "__main__":
    f = sys.argv[1] if len(sys.argv) > 1 else "worlds/world1.npy"
    run_headless(f)
