"""
benchmark_policies.py
Benchmarks RL model against FIXED_20/30/40/50/60 and RANDOM policies.
Reports full metrics table and ranking.
"""
import os
import sys
import numpy as np
import argparse
import random
from collections import defaultdict

import traci
from sumo_rl_env import SumoIntersectionEnv, TL_ID, PHASES, MIN_GREEN, MAX_GREEN, YELLOW_DURATION, ALL_RED_DURATION, APPROACH_LANES, ALL_LANES

ROUTES_DIR = os.path.join("sumo_scenarios", "routes")

EVAL_SCENARIOS = [
    "eval_balanced", "eval_ns", "eval_ew", "eval_peak",
    "low", "medium", "high", "burst", "asymmetric",
]

FIXED_TIMERS = [20, 30, 40, 50, 60]


# ── Policy runners ─────────────────────────────────────────────────────────────

def run_rl_policy(model, cfg_file, seed=0, n_episodes=3):
    from sumo_rl_env import SumoIntersectionEnv
    env = SumoIntersectionEnv(cfg_file=cfg_file, use_gui=False, seed=seed)
    results = []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        done = False
        ep_reward, ep_queues, ep_waits, ep_decisions = 0, [], [], 0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            ep_reward += reward
            ep_queues.append(info.get("total_queue", 0))
            ep_waits.append(info.get("total_wait", 0))
            ep_decisions += 1
        results.append({
            "total_reward": ep_reward,
            "avg_total_queue": np.mean(ep_queues),
            "avg_max_wait": np.mean(ep_waits),
            "throughput": ep_decisions,
            "decisions": ep_decisions,
        })
    env.close()
    return _aggregate(results)


def run_fixed_policy(fixed_duration, cfg_file, seed=0, n_episodes=3):
    """Fixed-time controller: alternate NS/EW every fixed_duration seconds."""
    results = []

    for ep in range(n_episodes):
        sumo_cmd = [
            "sumo", "-c", cfg_file,
            "--no-warnings", "--no-step-log",
            "--random", str(seed + ep),
            "--time-to-teleport", "300",
        ]
        traci.start(sumo_cmd)

        phase_idx = 0
        elapsed = 0
        in_transition = False
        transition_timer = 0

        ep_reward = 0
        ep_queues, ep_waits = [], []
        ep_decisions = 0

        traci.trafficlight.setPhase(TL_ID, PHASES[phase_idx])

        while traci.simulation.getMinExpectedNumber() > 0 and traci.simulation.getTime() < 3600:
            traci.simulationStep()

            if in_transition:
                transition_timer -= 1
                if transition_timer <= 0:
                    in_transition = False
                    traci.trafficlight.setPhase(TL_ID, PHASES[phase_idx])
            else:
                elapsed += 1
                if elapsed >= fixed_duration:
                    phase_idx = (phase_idx + 1) % len(PHASES)
                    yellow_phase = PHASES[phase_idx - 1] + 1
                    traci.trafficlight.setPhase(TL_ID, yellow_phase)
                    in_transition = True
                    transition_timer = YELLOW_DURATION + ALL_RED_DURATION
                    elapsed = 0
                    ep_decisions += 1

            total_queue = sum(traci.lane.getLastStepHaltingNumber(l) for l in ALL_LANES)
            total_wait = sum(traci.lane.getWaitingTime(l) for l in ALL_LANES)
            ep_queues.append(total_queue)
            ep_waits.append(total_wait)

            # Compute reward same as env
            departed = traci.simulation.getDepartedNumber()
            r = (
                -0.4 * np.clip(total_queue / 40.0, 0, 1)
                - 0.3 * np.clip(total_wait / 400.0, 0, 1)
                + 0.2 * np.clip(departed / 5.0, 0, 1)
            )
            ep_reward += r

        traci.close()
        results.append({
            "total_reward": ep_reward,
            "avg_total_queue": np.mean(ep_queues) if ep_queues else 0,
            "avg_max_wait": np.mean(ep_waits) if ep_waits else 0,
            "throughput": int(traci.simulation.getTime()) if False else ep_decisions,
            "decisions": ep_decisions,
        })

    return _aggregate(results)


def run_random_policy(cfg_file, seed=0, n_episodes=3):
    """Random policy: randomly keep or switch at each step."""
    env = SumoIntersectionEnv(cfg_file=cfg_file, use_gui=False, seed=seed)
    rng = random.Random(seed)
    results = []

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        done = False
        ep_reward, ep_queues, ep_waits, ep_decisions = 0, [], [], 0
        while not done:
            action = rng.randint(0, 1)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            ep_reward += reward
            ep_queues.append(info.get("total_queue", 0))
            ep_waits.append(info.get("total_wait", 0))
            ep_decisions += 1
        results.append({
            "total_reward": ep_reward,
            "avg_total_queue": np.mean(ep_queues),
            "avg_max_wait": np.mean(ep_waits),
            "throughput": ep_decisions,
            "decisions": ep_decisions,
        })

    env.close()
    return _aggregate(results)


def _aggregate(results):
    return {
        "total_reward":     np.mean([r["total_reward"]     for r in results]),
        "avg_total_queue":  np.mean([r["avg_total_queue"]  for r in results]),
        "avg_max_wait":     np.mean([r["avg_max_wait"]     for r in results]),
        "throughput":       np.mean([r["throughput"]       for r in results]),
        "decisions":        np.mean([r["decisions"]        for r in results]),
        "reward_std":       np.std( [r["total_reward"]     for r in results]),
    }


# ── Reporting ──────────────────────────────────────────────────────────────────

def print_benchmark_table(all_results):
    """all_results: dict policy_name -> list of per-scenario dicts"""
    policies = list(all_results.keys())
    scenarios = EVAL_SCENARIOS

    print("\n" + "="*90)
    print("  BENCHMARK RESULTS — Total Reward per Scenario")
    print("="*90)

    header = f"{'Scenario':<20}" + "".join(f"{p:>12}" for p in policies)
    print(header)
    print("-"*90)

    policy_totals = defaultdict(float)
    for scenario in scenarios:
        row = f"{scenario:<20}"
        for policy in policies:
            val = all_results[policy].get(scenario, {}).get("total_reward", float("nan"))
            row += f"{val:>12.1f}"
            policy_totals[policy] += val if not np.isnan(val) else 0
        print(row)

    print("-"*90)
    avg_row = f"{'AVERAGE':<20}"
    for policy in policies:
        avg_row += f"{policy_totals[policy]/len(scenarios):>12.1f}"
    print(avg_row)

    # Queue table
    print("\n" + "="*90)
    print("  BENCHMARK RESULTS — Avg Queue per Scenario")
    print("="*90)
    print(header)
    print("-"*90)
    for scenario in scenarios:
        row = f"{scenario:<20}"
        for policy in policies:
            val = all_results[policy].get(scenario, {}).get("avg_total_queue", float("nan"))
            row += f"{val:>12.1f}"
        print(row)

    # Ranking
    print("\n" + "="*90)
    print("  FINAL RANKING (by average total reward)")
    print("="*90)
    ranking = sorted(
        [(p, policy_totals[p] / len(scenarios)) for p in policies],
        key=lambda x: x[1], reverse=True
    )
    for rank, (policy, avg_reward) in enumerate(ranking, 1):
        marker = " ✓ BEST" if rank == 1 else ""
        print(f"  #{rank:>2}  {policy:<15}  avg_reward={avg_reward:>10.2f}{marker}")

    # Check if RL wins
    rl_policies = [p for p in policies if p.startswith("RL")]
    fixed_policies = [p for p in policies if p.startswith("FIXED")]
    if rl_policies and fixed_policies:
        rl_avg = max(policy_totals[p] / len(scenarios) for p in rl_policies)
        fixed_avg = max(policy_totals[p] / len(scenarios) for p in fixed_policies)
        print(f"\n  RL best avg:    {rl_avg:.2f}")
        print(f"  Fixed best avg: {fixed_avg:.2f}")
        if rl_avg > fixed_avg:
            print("  ✓ SUCCESS: RL outperforms all fixed-timer policies!")
        else:
            print("  ✗ RL did not beat fixed timers — retrain recommended.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", required=True,
                        help="Paths to trained RL model(s)")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--episodes", type=int, default=3)
    args = parser.parse_args()

    os.environ["LIBSUMO_AS_TRACI"] = "1"

    from stable_baselines3 import PPO

    all_results = {}

    # ── RL policies ───────────────────────────────────────────────────────────
    for model_path in args.models:
        # Remove .zip extension if present (PPO.load() adds it automatically)
        clean_path = model_path.rstrip('.zip') if model_path.endswith('.zip') else model_path
        
        # Check if model file exists
        model_files = [clean_path + ".zip", clean_path]
        model_exists = any(os.path.exists(f) for f in model_files)
        if not model_exists:
            print(f"ERROR: Model file not found: {clean_path}.zip")
            print(f"  Please train a model first using: python train_best_rl.py")
            continue
        
        policy_name = f"RL_{os.path.basename(clean_path)}"
        model = PPO.load(clean_path)
        all_results[policy_name] = {}
        print(f"\nBenchmarking {policy_name}...")
        for scenario in EVAL_SCENARIOS:
            cfg_file = os.path.join(ROUTES_DIR, f"{scenario}.sumocfg")
            if not os.path.exists(cfg_file):
                continue
            r = run_rl_policy(model, cfg_file, seed=args.seeds[0], n_episodes=args.episodes)
            all_results[policy_name][scenario] = r
            print(f"  {scenario:<20} reward={r['total_reward']:>8.1f}  queue={r['avg_total_queue']:>6.1f}")

    # ── Fixed-timer policies ──────────────────────────────────────────────────
    for duration in FIXED_TIMERS:
        policy_name = f"FIXED_{duration}"
        all_results[policy_name] = {}
        print(f"\nBenchmarking {policy_name}...")
        for scenario in EVAL_SCENARIOS:
            cfg_file = os.path.join(ROUTES_DIR, f"{scenario}.sumocfg")
            if not os.path.exists(cfg_file):
                continue
            r = run_fixed_policy(duration, cfg_file, seed=args.seeds[0], n_episodes=args.episodes)
            all_results[policy_name][scenario] = r
            print(f"  {scenario:<20} reward={r['total_reward']:>8.1f}  queue={r['avg_total_queue']:>6.1f}")

    # ── Random policy ─────────────────────────────────────────────────────────
    all_results["RANDOM"] = {}
    print("\nBenchmarking RANDOM...")
    for scenario in EVAL_SCENARIOS:
        cfg_file = os.path.join(ROUTES_DIR, f"{scenario}.sumocfg")
        if not os.path.exists(cfg_file):
            continue
        r = run_random_policy(cfg_file, seed=args.seeds[0], n_episodes=args.episodes)
        all_results["RANDOM"][scenario] = r
        print(f"  {scenario:<20} reward={r['total_reward']:>8.1f}  queue={r['avg_total_queue']:>6.1f}")

    # ── Print final table ─────────────────────────────────────────────────────
    print_benchmark_table(all_results)
