"""Simulates server conditions: includes time_penalty like GitHub Actions."""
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

def run_server_sim(map_file):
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
    # Simulate server time: our local time * ~8x slowdown factor for GitHub Actions
    server_time = elapsed * 8
    time_penalty = server_time * 0.2
    event_penalty = env.accumulated_penalties
    final_score = base_score - step_penalty - time_penalty - event_penalty
    return env.step_count, accuracy, coverage, base_score, step_penalty, time_penalty, event_penalty, final_score, elapsed

total = 0
count = 0
print(f"{'Map':<12} {'Steps':>5} {'Acc%':>6} {'Cov%':>6} {'Base':>6} {'StepP':>6} {'TimeP':>6} {'EvtP':>5} {'FINAL':>7} {'LocalT':>7}")
print("=" * 80)

for i in range(1, 9):
    wf = f"worlds/world{i}.npy"
    steps, acc, cov, base, sp, tp, ep, final, lt = run_server_sim(wf)
    name = f"world{i}"
    print(f"{name:<12} {steps:>5} {acc*100:>5.1f}% {cov*100:>5.1f}% {base:>6.2f} {sp:>6.1f} {tp:>6.2f} {ep:>5.0f} {final:>7.2f} {lt:>6.3f}s")
    total += final
    count += 1

# 2 random maps
for i in range(1, 3):
    import random
    np.random.seed(None)
    random.seed(None)
    grid = np.zeros((20, 20), dtype=int)
    grid[:, 0] = 1; grid[:, -1] = 1; grid[0, :] = 1; grid[-1, :] = 1
    for _ in range(int(400 * 0.15)):
        r = random.randint(1, 18); c = random.randint(1, 18)
        if not (1 <= r <= 3 and 1 <= c <= 3): grid[r, c] = 1
    np.save("worlds/_tmp_random.npy", grid)
    steps, acc, cov, base, sp, tp, ep, final, lt = run_server_sim("worlds/_tmp_random.npy")
    print(f"{'random'+str(i):<12} {steps:>5} {acc*100:>5.1f}% {cov*100:>5.1f}% {base:>6.2f} {sp:>6.1f} {tp:>6.2f} {ep:>5.0f} {final:>7.2f} {lt:>6.3f}s")
    total += final
    count += 1

print("=" * 80)
print(f"ESTIMATED SERVER AVERAGE: {total/count:.2f}")
