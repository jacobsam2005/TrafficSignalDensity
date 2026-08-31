# 🚦 TrafficSignalDensity — Intelligent Traffic Signal Control

> An end-to-end system combining **Computer Vision (YOLOv8/YOLO11)** and **Deep Reinforcement Learning (PPO)** to eliminate fixed-timer inefficiency at urban intersections.

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-yellow.svg)](https://python.org)
[![SUMO](https://img.shields.io/badge/SUMO-1.18%2B-green.svg)](https://eclipse.dev/sumo/)

---

## 📋 Table of Contents

- [Overview](#overview)
- [Key Results](#key-results)
- [Architecture](#architecture)
- [Features](#features)
- [Installation](#installation)
- [Usage](#usage)
  - [Vehicle Counting & Junction Analysis](#vehicle-counting--junction-analysis)
  - [Dynamic Signal Timer](#dynamic-signal-timer)
  - [RL Training Pipeline](#rl-training-pipeline)
  - [Benchmarking](#benchmarking)
- [Project Structure](#project-structure)
- [Research Paper](#research-paper)
- [Contributing](#contributing)
- [License](#license)

---

## Overview

Traditional traffic signals operate on fixed timers — a 40-second green for a lane with 2 cars wastes 30+ seconds. **TrafficSignalDensity** solves this with two complementary approaches:

1. **Vision-Driven Dynamic Timers** — YOLO11x detects and counts vehicles at each approach of an intersection. Green time is allocated proportionally to density, cutting wasted signal time by up to 50%.

2. **Deep Reinforcement Learning Controller** — A PPO agent trained in SUMO simulation learns when to switch phases using a 24-dimensional observation space and a multi-objective reward function, achieving state-of-the-art results across diverse traffic patterns.

---

## Key Results

| Metric | Improvement over Fixed Timers |
|---|---|
| 🏆 Average Reward | **+72%** |
| 📉 Queue Length | **−63%** |
| ⏱️ Wait Time | **−57%** |
| ⚖️ Fairness (max wait) | **+63%** |
| 🚗 Throughput | **+14%** |

> Benchmarked against 20s, 30s, 40s, 50s, and 60s fixed-cycle baselines across 9 evaluation scenarios. See [RESEARCH_PAPER_RESULTS.md](RESEARCH_PAPER_RESULTS.md) for full details.

---

## Architecture

```
┌────────────────────────────────────────────────────────────────────┐
│                   Traffic Camera / Video Feed                      │
└───────────────────────────┬────────────────────────────────────────┘
                            │
                            ▼
              ┌──────────────────────────┐
              │  YOLO11x / YOLO-World    │
              │  Vehicle Detection       │
              │  (6+ classes, conf 0.10) │
              └─────────┬────────────────┘
                        │ Vehicle counts per approach
          ┌─────────────┴──────────────┐
          ▼                            ▼
┌──────────────────────┐   ┌──────────────────────────────┐
│ Heuristic Controller │   │ RL Controller (PPO)          │
│ ─────────────────    │   │ ──────────────────           │
│ • Proportional green │   │ • 24-dim state space         │
│   allocation         │   │ • 5-term composite reward    │
│ • 4-junction ranking │   │ • 3-stage curriculum         │
│ • Real-time CLI      │   │ • SUMO simulation            │
│   dashboard          │   │ • Min/Max green constraints  │
└──────────────────────┘   └──────────────────────────────┘
```

---

## Features

- **Multi-Model Detection** — YOLO11x (high accuracy) + YOLO-World (open vocabulary, zero-shot)
- **6 Vehicle Classes** — Car, Truck, Bus, Motorcycle, Bicycle, Ambulance
- **4-Junction Dashboard** — Side-by-side comparison with priority ranking and congestion levels
- **Dynamic Signal Timer** — Terminal-based real-time countdown with ANSI color bars
- **Custom Gymnasium Environment** — Full SUMO integration via TraCI/Libsumo
- **Curriculum Learning** — 3-stage progressive training (Easy → Mixed → Stress)
- **Comprehensive Benchmarking** — Automated comparison against fixed-timer baselines
- **Safety Constraints** — Minimum 10s green, maximum 60s green, proper yellow/all-red transitions

---

## Installation

### Prerequisites

- Python 3.8+
- [Eclipse SUMO](https://eclipse.dev/sumo/) 1.18+ (set `SUMO_HOME` environment variable)
- CUDA-compatible GPU (recommended for YOLO inference)

### Setup

```bash
# Clone the repository
git clone https://github.com/jacobsam2005/TrafficSignalDensity.git
cd TrafficSignalDensity

# Create virtual environment
python -m venv venv
source venv/bin/activate      # Linux/macOS
venv\Scripts\activate         # Windows

# Install dependencies
pip install -r requirements.txt

# Install RL dependencies
pip install stable-baselines3 gymnasium
```

### Download YOLO Models

Model weights (`.pt` files) are excluded from the repository due to size. Download them:

```bash
# YOLO11x (recommended for production)
pip install ultralytics
yolo export model=yolo11x.pt

# YOLOv8x-World (for open-vocabulary detection)
# Download from https://docs.ultralytics.com/models/yolo-world/
```

---

## Usage

### Vehicle Counting & Junction Analysis

```bash
# Count vehicles in a single image
python count.py image --source trafficphoto1.jpg

# Count vehicles in a video
python count.py video --source trafficvideo.mp4

# 4-junction comparison with priority ranking
python count.py junction j1=junction1.jpeg j2=junction2.jpeg j3=junction3.jpeg j4=junction4.jpeg
```

### Dynamic Signal Timer

```bash
# Run with real junction images
python signal_timer.py junction1.jpeg junction2.jpeg junction3.jpeg junction4.jpeg

# Demo mode (simulated counts)
python signal_timer.py demo
```

### RL Training Pipeline

```bash
# Step 1: Generate SUMO route files
python generate_routes.py

# Step 2: Train PPO agent with curriculum learning
python train_best_rl.py

# Step 3: Evaluate trained model
python evaluate_trained_dqn_timer_sumo.py
```

### Benchmarking

```bash
# Compare RL agent against all fixed-timer baselines
python benchmark_policies.py
```

> For detailed RL documentation, see [README_RL.md](README_RL.md).

---

## Project Structure

```
TrafficSignalDensity/
├── count.py                          # Vehicle counter & 4-junction dashboard
├── signal_timer.py                   # Dynamic signal timer simulator
├── yoloworld.py                      # Open-vocabulary YOLO-World detection
│
├── sumo_rl_env.py                    # Custom Gymnasium environment (SUMO)
├── train_best_rl.py                  # PPO training with curriculum learning
├── evaluate_trained_dqn_timer_sumo.py # Model evaluation script
├── benchmark_policies.py             # Comparative benchmark suite
├── generate_routes.py                # SUMO route file generator
│
├── sumo_scenarios/
│   ├── timer_intersections/          # SUMO network definitions
│   └── routes/                       # Generated route & config files
│
├── ultralytics_custom/               # Custom Ultralytics YOLO package
├── models/                           # Trained RL model checkpoints
├── figure/                           # Architecture & result diagrams
├── logs/                             # Training logs (TensorBoard)
│
├── requirements.txt                  # Python dependencies
├── setup.py                          # Package setup
├── setup.cfg                         # Linter & tool configuration
├── mkdocs.yml                        # Documentation site config
├── .pre-commit-config.yaml           # Git pre-commit hooks
│
├── RESEARCH_PAPER_RESULTS.md         # Full research paper & benchmarks
├── README_RL.md                      # RL subsystem documentation
├── CONTRIBUTING.md                   # Contribution guidelines
├── Autonomous_Traffic_Control.pdf    # Research paper (PDF)
└── LICENSE                           # Apache 2.0
```

---

## Research Paper

The full research methodology, mathematical formulations, and experimental results are documented in:

- 📄 [RESEARCH_PAPER_RESULTS.md](RESEARCH_PAPER_RESULTS.md) — Markdown version with tables and analysis
- 📄 [Autonomous_Traffic_Control.pdf](Autonomous_Traffic_Control.pdf) — PDF version

### RL Reward Function

$$R_t = -0.4 \cdot r_{\text{queue}} - 0.3 \cdot r_{\text{wait}} + 0.2 \cdot r_{\text{throughput}} - 0.05 \cdot r_{\text{fairness}} - 0.05 \cdot r_{\text{switch}}$$

---

## Contributing

We welcome contributions! Please read [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines on:

- Submitting pull requests
- Reporting bugs
- Code style and formatting
- Documentation standards

---

## License

This project is licensed under the **Apache License 2.0** — see the [LICENSE](LICENSE) file for details.

---

<p align="center">
  <b>Built with ❤️ for smarter cities</b>
</p>
