"""
train_best_rl.py
Trains a PPO agent on the single-intersection environment.
Uses curriculum learning across 3 stages and multiple seeds.
"""
import os
import argparse
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import (
    EvalCallback, CheckpointCallback, BaseCallback
)
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from sumo_rl_env import SumoIntersectionEnv

# ── Paths ─────────────────────────────────────────────────────────────────────
ROUTES_DIR = os.path.join("sumo_scenarios", "routes")
MODELS_DIR = "models"
LOGS_DIR   = "logs"
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)

# ── Curriculum stages ─────────────────────────────────────────────────────────
CURRICULUM = [
    # Stage 1: easy
    {
        "name": "stage1_easy",
        "scenarios": ["low", "medium"],
        "timesteps": 100_000,
    },
    # Stage 2: mixed
    {
        "name": "stage2_mixed",
        "scenarios": ["medium", "high", "ns_heavy", "ew_heavy"],
        "timesteps": 200_000,
    },
    # Stage 3: stress
    {
        "name": "stage3_stress",
        "scenarios": ["high", "burst", "asymmetric", "ns_heavy", "ew_heavy"],
        "timesteps": 200_000,
    },
]

EVAL_SCENARIOS = ["eval_balanced", "eval_ns", "eval_ew", "eval_peak"]


class RewardLoggerCallback(BaseCallback):
    """Logs reward components to stdout every N steps."""
    def __init__(self, log_freq=5000, verbose=0):
        super().__init__(verbose)
        self.log_freq = log_freq

    def _on_step(self):
        if self.n_calls % self.log_freq == 0:
            infos = self.locals.get("infos", [{}])
            if infos and "r_queue" in infos[0]:
                info = infos[0]
                print(
                    f"  Step {self.n_calls:>8d} | "
                    f"queue={info.get('r_queue', 0):.3f} "
                    f"wait={info.get('r_wait', 0):.3f} "
                    f"thru={info.get('r_throughput', 0):.3f} "
                    f"fair={info.get('r_fairness', 0):.3f}"
                )
        return True


def make_env(cfg_file, seed=0):
    def _init():
        env = SumoIntersectionEnv(cfg_file=cfg_file, use_gui=False, seed=seed)
        env = Monitor(env)
        return env
    return _init

def train_seed(seed):
    print(f"\n{'='*60}")
    print(f"  Training with seed={seed}")
    print(f"{'='*60}")

    model = None

    for stage_idx, stage in enumerate(CURRICULUM):
        print(f"\n--- Curriculum Stage {stage_idx+1}: {stage['name']} ---")

        # Build vectorized env rotating through stage scenarios
        cfg_files = [
            os.path.join(ROUTES_DIR, f"{s}.sumocfg")
            for s in stage["scenarios"]
            if os.path.exists(os.path.join(ROUTES_DIR, f"{s}.sumocfg"))
        ]
        if not cfg_files:
            print(f"  No config files found for stage {stage['name']}, skipping.")
            continue

        # Use first scenario for eval during training
        eval_cfg = os.path.join(ROUTES_DIR, f"{EVAL_SCENARIOS[0]}.sumocfg")

        # Rotate scenarios across parallel envs
        env_fns = [
            make_env(cfg_files[i % len(cfg_files)], seed=seed + i)
            for i in range(min(4, len(cfg_files)))
        ]
        vec_env = DummyVecEnv(env_fns)

        if model is None:
            model = PPO(
                "MlpPolicy",
                vec_env,
                learning_rate=3e-4,
                n_steps=2048,
                batch_size=256,
                n_epochs=10,
                gamma=0.99,
                gae_lambda=0.95,
                clip_range=0.2,
                ent_coef=0.01,
                vf_coef=0.5,
                max_grad_norm=0.5,
                policy_kwargs=dict(
                    net_arch=[dict(pi=[256, 256], vf=[256, 256])],
                    activation_fn=torch.nn.ReLU,
                ),
                tensorboard_log=LOGS_DIR,
                seed=seed,
                verbose=0,
            )
        else:
            model.set_env(vec_env)

        callbacks = [RewardLoggerCallback(log_freq=10000)]

        # Add eval callback if eval scenario exists
        if os.path.exists(eval_cfg):
            eval_env = DummyVecEnv([make_env(eval_cfg, seed=seed + 99)])
            eval_cb = EvalCallback(
                eval_env,
                best_model_save_path=os.path.join(MODELS_DIR, f"best_seed{seed}"),
                log_path=LOGS_DIR,
                eval_freq=max(stage["timesteps"] // 10, 5000),
                n_eval_episodes=3,
                deterministic=True,
                verbose=0,
            )
            callbacks.append(eval_cb)

        model.learn(
            total_timesteps=stage["timesteps"],
            callback=callbacks,
            reset_num_timesteps=(stage_idx == 0),
            tb_log_name=f"PPO_seed{seed}",
        )

        vec_env.close()

        # Save checkpoint after each stage
        ckpt_path = os.path.join(MODELS_DIR, f"ppo_seed{seed}_{stage['name']}")
        model.save(ckpt_path)
        print(f"  Checkpoint saved: {ckpt_path}")

    # Save final model
    final_path = os.path.join(MODELS_DIR, f"ppo_final_seed{seed}")
    model.save(final_path)
    print(f"\n  Final model saved: {final_path}")
    return final_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2],
                        help="Random seeds to train")
    args = parser.parse_args()

    os.environ["LIBSUMO_AS_TRACI"] = "1"

    # First generate routes if not already done
    if not os.path.exists(ROUTES_DIR) or not os.listdir(ROUTES_DIR):
        print("Generating route files...")
        import generate_routes
        base_dir = ROUTES_DIR
        for name, cfg in generate_routes.SCENARIOS.items():
            generate_routes.generate_routes(name, cfg, base_dir)
            generate_routes.generate_sumo_cfg(name, base_dir)

    saved_models = []
    for seed in args.seeds:
        path = train_seed(seed)
        saved_models.append(path)

    print("\n" + "="*60)
    print("Training complete!")
    print("Trained models:")
    for p in saved_models:
        print(f"  {p}")
    print("\nNext: Run benchmark_all.py to compare against fixed timers.")