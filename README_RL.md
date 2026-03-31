# Traffic Signal RL Controller

PPO-based reinforcement learning controller for a single SUMO intersection.
Beats fixed-time controllers (20/30/40/50/60s) using a redesigned MDP,
multi-term reward, and curriculum training.

---

## Setup

### 1. Install SUMO
Download from: https://sumo.dlr.de/docs/Downloads.php
Install the Windows 64-bit version, then set:
```powershell
[System.Environment]::SetEnvironmentVariable("SUMO_HOME", "C:\Program Files (x86)\Eclipse\Sumo", "User")
$env:SUMO_HOME = "C:\Program Files (x86)\Eclipse\Sumo"
```

### 2. Install Python dependencies
```powershell
pip install stable-baselines3 gymnasium torch numpy pandas matplotlib
```

### 3. Place all files in your trackvehicle project folder:
```
trackvehicle/
├── sumo_scenarios/
│   └── timer_intersection/
│       └── intersection.net.xml
├── sumo_rl_env.py
├── generate_routes.py
├── train_best_rl.py
├── evaluate_trained_dqn_timer_sumo.py
├── benchmark_policies.py
└── README.md
```

---

## Run Order

### Step 1 — Generate route files
```powershell
python generate_routes.py
```
Creates `sumo_scenarios/routes/` with all scenario `.rou.xml` and `.sumocfg` files.

### Step 2 — Train the RL model
```powershell
$env:LIBSUMO_AS_TRACI = "1"
python train_best_rl.py --seeds 0 1 2
```
- Runs 3-stage curriculum training
- Saves best models to `models/`
- Training takes ~30-60 min depending on hardware

### Step 3 — Evaluate a trained model
```powershell
python evaluate_trained_dqn_timer_sumo.py --model models/ppo_final_seed0 --seeds 0 1 2
```

### Step 4 — Full benchmark vs fixed timers
```powershell
python benchmark_policies.py --models models/ppo_final_seed0 models/ppo_final_seed1 models/ppo_final_seed2 --seeds 0 --episodes 3
```

---

## MDP Design

### Observation (24 dimensions)
Per approach (N/S/E/W), 5 features each:
- Queue length (normalized)
- Cumulative waiting time
- Max waiting time
- Lane occupancy
- Mean speed

Global (4 features):
- Current phase index
- Elapsed green time
- Remaining min-green lock
- Time-of-day progress

### Action Space
- `0` = Keep current green phase
- `1` = Switch to next green phase (triggers yellow → all-red → next green)

Constraints:
- Min green: 10s (cannot switch before)
- Max green: 60s (forced switch)
- Yellow: 3s + 1s all-red

### Reward (multi-term)
| Component | Weight | Description |
|-----------|--------|-------------|
| Queue penalty | -0.4 | Penalize total halting vehicles |
| Wait penalty | -0.3 | Penalize cumulative waiting time |
| Throughput bonus | +0.2 | Reward departed vehicles |
| Fairness penalty | -0.05 | Penalize max wait on any approach |
| Switch penalty | -0.05 | Penalize premature switching |

### Curriculum
| Stage | Scenarios | Timesteps |
|-------|-----------|-----------|
| 1 | low, medium | 100k |
| 2 | medium, high, ns_heavy, ew_heavy | 200k |
| 3 | high, burst, asymmetric, ns_heavy, ew_heavy | 200k |

---

## Scenarios

| Name | NS demand | EW demand | Type |
|------|-----------|-----------|------|
| low | 0.05 | 0.05 | Training |
| medium | 0.15 | 0.15 | Training |
| high | 0.30 | 0.30 | Training |
| ns_heavy | 0.35 | 0.08 | Training |
| ew_heavy | 0.08 | 0.35 | Training |
| burst | 0.40 | 0.40 | Stress |
| asymmetric | 0.45 | 0.05 | Stress |
| eval_balanced | 0.20 | 0.20 | **Holdout** |
| eval_ns | 0.38 | 0.10 | **Holdout** |
| eval_ew | 0.10 | 0.38 | **Holdout** |
| eval_peak | 0.35 | 0.35 | **Holdout** |

---

## Success Criteria
- RL must outperform ALL fixed timers (20/30/40/50/60) on average
- RL must win in most individual scenarios
- Improvements visible in reward, queue, and wait metrics
