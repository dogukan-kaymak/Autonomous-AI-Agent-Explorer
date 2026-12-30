# Autonomous AI Agent Explorer (Pathfinding & Mapping)

![Python](https://img.shields.io/badge/Language-Python-blue.svg) ![AI](https://img.shields.io/badge/Domain-Artificial_Intelligence-purple.svg) ![Pathfinding](https://img.shields.io/badge/Algorithm-Turn--Cost--Aware_Dijkstra-red.svg) ![Mapping](https://img.shields.io/badge/Mapping-Occupancy_Grid-orange.svg)

[🇹🇷 Türkçe Sürüm İçin Tıklayın (Turkish Version)](README.tr.md)

## Overview
This project features a fully autonomous AI agent designed to explore and map unknown 2D grid environments using noisy sensor data. Built from scratch in Python, the agent implements advanced pathfinding algorithms and probabilistic mapping techniques to efficiently navigate, discover frontiers, and construct accurate ground-truth representations of its surroundings.

## Key Technical Implementations

* **Turn-Cost-Aware Dijkstra Pathfinding:** Instead of relying on traditional BFS/DFS, the agent utilizes a custom modified Dijkstra algorithm that penalizes rotational maneuvers. This ensures the robot prefers straight lines, minimizing the total simulation step cost and optimizing energy efficiency.
* **Probabilistic Occupancy Grid Mapping:** The robot processes noisy distance sensor data to build a probabilistic map of the environment. Ray-casting algorithms dynamically update cell states (Free, Occupied, Unknown) by filtering out sensor anomalies over time.
* **Frontier-Based Exploration:** The agent autonomously identifies "frontiers" (the borders between known free space and unknown territory) and actively navigates toward them to maximize exploration coverage.
* **Smart Spin-Scan Strategy:** Upon arriving at a new frontier, the agent queues strategic 360-degree rotational scans to gather maximum sensor data before committing to a new path.

## Project Structure

* `student_code/agent.py`: The core AI brain containing the Dijkstra logic, frontier detection, and mapping updates.
* `student_code/occupancy_grid.py`: Data structure handling probabilistic grid updates and ray-casting algorithms.
* `environment/`: Simulation core, physics engine, and noisy sensor models.
* `run_simulation.py`: Main entry point to launch the visualizer and test the AI against various generated worlds.

## How to Run

1. Clone the repository.
2. Ensure you have the required dependencies: `pip install numpy matplotlib`
3. Run the autonomous simulation:
   ```bash
   python run_simulation.py
   ```
4. To test the agent against a specific challenging map:
   ```bash
   python run_simulation.py worlds/world1.npy
   ```

## Performance Metrics
Average of 20 runs on each of the 8 included maps, with noisy sensor data:

| Map | Steps | Accuracy | Coverage |
|---|---|---|---|
| world1 | 378 | 95.5% | 95.9% |
| world2 | 345 | 96.3% | 96.9% |
| world3 | 325 | 97.1% | 98.1% |
| world4 | 319 | 97.4% | 98.2% |
| world5 | 340 | 96.2% | 97.2% |
| world6 | 323 | 97.0% | 97.8% |
| world7 | 386 | 93.9% | 94.5% |
| world8 | 382 | 94.0% | 94.4% |
| **Average** | **350** | **95.9%** | **96.6%** |

![Real map and the map built by the agent](photos/world1_result.png)
