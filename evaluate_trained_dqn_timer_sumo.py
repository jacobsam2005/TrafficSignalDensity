"""
evaluate_trained_dqn_timer_sumo.py
Evaluates a trained RL model on all scenarios and reports detailed metrics.
"""
import os
import sys
import numpy as np
import argparse
from stable_baselines3 import PPO
from sumo_rl_env import SumoIntersectionEnv

ROUTES_DIR = os.path.join("sumo_scenarios", "routes")

EVAL_SCENARIOS = [
    "eval_balanced", "eval_ns", "eval_ew", "eval_peak",
    "low", "medium", "high", "burst", "asymmetric",
]


def evaluate_model(model_path, scenario_name, seed=0, n_episodes=3):
    cfg_file = os.path.join(ROUTES_DIR, f"{scenario_name}.sumocfg")
    if not os.path.exists(cfg_file):
        print(f"  Config not found: {cfg_file}")
        return None

    model = PPO.load(model_path)
    env = SumoIntersectionEnv(cfg_file=cfg_file, use_gui=False, seed=seed)

    all_rewards, all_queues, all_waits, all_throughputs, all_decisions = [], [], [], [], []

    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed + ep)
        done = False
        ep_reward = 0
        ep_queues, ep_waits = [], []
        ep_throughput = 0
        ep_decisions = 0

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            ep_reward += reward
            ep_queues.append(info.get("total_queue", 0))
            ep_waits.append(info.get("total_wait", 0))
            ep_throughput = info.get("step", 0)
            ep_decisions += 1

        all_rewards.append(ep_reward)
        all_queues.append(np.mean(ep_queues))
        all_waits.append(np.mean(ep_waits))
        all_throughputs.append(ep_throughput)
        all_decisions.append(ep_decisions)

    env.close()

    return {
        "scenario": scenario_name,
        "decisions": np.mean(all_decisions),
        "total_reward": np.mean(all_rewards),
        "avg_reward_per_decision": np.mean(all_rewards) / max(np.mean(all_decisions), 1),
        "avg_total_queue": np.mean(all_queues),
        "avg_max_wait": np.mean(all_waits),
        "throughput": np.mean(all_throughputs),
        "reward_std": np.std(all_rewards),
    }


def print_results(results, model_name):
    print(f"\n{'='*70}")
    print(f"  Results for: {model_name}")
    print(f"{'='*70}")
    print(f"{'Scenario':<20} {'Reward':>10} {'Queue':>10} {'Wait':>10} {'Thru':>10}")
    print("-"*70)

    total_reward, total_queue, total_wait, total_thru = 0, 0, 0, 0
    count = 0
    for r in results:
        if r is None:
            continue
        print(
            f"{r['scenario']:<20} "
            f"{r['total_reward']:>10.2f} "
            f"{r['avg_total_queue']:>10.2f} "
            f"{r['avg_max_wait']:>10.2f} "
            f"{r['throughput']:>10.0f}"
        )
        total_reward += r['total_reward']
        total_queue += r['avg_total_queue']
        total_wait += r['avg_max_wait']
        total_thru += r['throughput']
        count += 1

    if count > 0:
        print("-"*70)
        print(
            f"{'AVERAGE':<20} "
            f"{total_reward/count:>10.2f} "
            f"{total_queue/count:>10.2f} "
            f"{total_wait/count:>10.2f} "
            f"{total_thru/count:>10.0f}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Path to trained model (.zip)")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--episodes", type=int, default=3)
    args = parser.parse_args()

    os.environ["LIBSUMO_AS_TRACI"] = "1"

    all_seed_results = []
    for seed in args.seeds:
        print(f"\nEvaluating seed={seed}...")
        results = []
        for scenario in EVAL_SCENARIOS:
            r = evaluate_model(args.model, scenario, seed=seed, n_episodes=args.episodes)
            if r:
                results.append(r)
        all_seed_results.append(results)
        print_results(results, f"{args.model} (seed={seed})")

    # Cross-seed summary
    print(f"\n{'='*70}")
    print("  Cross-seed summary")
    print(f"{'='*70}")
    rewards = [
        np.mean([r['total_reward'] for r in seed_res])
        for seed_res in all_seed_results
    ]
    print(f"  Mean reward across seeds: {np.mean(rewards):.2f} ± {np.std(rewards):.2f}")
