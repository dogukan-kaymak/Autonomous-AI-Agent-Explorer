"""Simple clean benchmark."""
import os, sys, time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.pause = lambda x: None
plt.show = lambda *a, **k: None

from environment.core import MultiAgentEnv
from student_code.occupancy_grid import OccupancyGrid
from student_code.agent import SingleAgent

def run_one(map_file):
    map_data = np.load(map_file)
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
    accuracy, coverage = env.evaluate_map_metrics()
    base_score = 100 * (accuracy * coverage)
    step_penalty = max(0, env.step_count - 400) * 0.1
    time_penalty = elapsed * 0.2
    event_penalty = env.accumulated_penalties
    final_score = base_score - step_penalty - time_penalty - event_penalty
    return env.step_count, accuracy, coverage, base_score, step_penalty, time_penalty, event_penalty, final_score

worlds = [f"worlds/world{i}.npy" for i in range(1, 9)]
all_finals = []
print(f"{'Map':<10} {'Steps':>6} {'Acc%':>6} {'Cov%':>6} {'Base':>7} {'StepP':>7} {'TimeP':>7} {'EvtP':>7} {'FINAL':>8}")
print("=" * 75)
for wf in worlds:
    results = []
    for _ in range(3):
        results.append(run_one(wf))
    # Show average
    avg = [sum(x)/3 for x in zip(*results)]
    name = os.path.basename(wf).replace('.npy','')
    steps, acc, cov, base, sp, tp, ep, final = avg
    print(f"{name:<10} {steps:>6.0f} {acc*100:>5.1f}% {cov*100:>5.1f}% {base:>7.2f} {sp:>7.2f} {tp:>7.2f} {ep:>7.2f} {final:>8.2f}")
    all_finals.append(final)

print("=" * 75)
print(f"AVERAGE FINAL SCORE: {sum(all_finals)/len(all_finals):.2f}")
