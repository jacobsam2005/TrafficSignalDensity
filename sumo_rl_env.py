"""
sumo_rl_env.py
Custom Gymnasium environment for single-intersection traffic signal control.
Full MDP redesign with rich observations, multi-term reward, and phase constraints.
"""
import os
import sys
import numpy as np
import gymnasium as gym
from gymnasium import spaces

# ── SUMO / TraCI setup ────────────────────────────────────────────────────────
if "SUMO_HOME" not in os.environ:
    raise EnvironmentError("SUMO_HOME not set. Please set it before running.")

tools = os.path.join(os.environ["SUMO_HOME"], "tools")
if tools not in sys.path:
    sys.path.append(tools)

import traci

# ── Constants ─────────────────────────────────────────────────────────────────
PHASES = [0, 2]          # valid green phase indices (skip yellow=1,3)
MIN_GREEN = 10           # seconds
MAX_GREEN = 60           # seconds
YELLOW_DURATION = 3      # seconds
ALL_RED_DURATION = 1     # seconds

# Approach lanes per direction
APPROACH_LANES = {
    "N": ["N2J_0", "N2J_1"],
    "S": ["S2J_0", "S2J_1"],
    "E": ["E2J_0", "E2J_1"],
    "W": ["W2J_0", "W2J_1"],
}
ALL_LANES = [l for lanes in APPROACH_LANES.values() for l in lanes]
N_APPROACHES = len(APPROACH_LANES)   # 4
TL_ID = "J0"

# Observation dimensions:
# Per approach (4): queue, cum_wait, max_wait, occupancy, mean_speed = 5 each → 20
# Global: current_phase_idx, elapsed_green, remaining_lock, time_progress = 4
OBS_DIM = N_APPROACHES * 5 + 4


class SumoIntersectionEnv(gym.Env):
    """
    Single-intersection traffic signal control environment.

    Action space (Discrete 2):
        0 = keep current green phase
        1 = switch to next green phase (triggers yellow → all-red → next green)

    Observation space (Box, OBS_DIM):
        Normalized per-approach stats + global phase info.

    Reward:
        Multi-term: queue penalty + delay penalty + throughput bonus
                  + fairness penalty + switch penalty.
    """

    metadata = {"render_modes": []}

    def __init__(self, cfg_file, use_gui=False, seed=0, sim_step=1):
        super().__init__()
        self.cfg_file = cfg_file
        self.use_gui = use_gui
        self.seed_val = seed
        self.sim_step = sim_step

        self.action_space = spaces.Discrete(2)  # 0=keep, 1=switch
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(OBS_DIM,), dtype=np.float32
        )

        self._sumo_running = False
        self._phase_idx = 0          # index into PHASES list
        self._elapsed_green = 0
        self._in_transition = False  # True during yellow/all-red
        self._transition_timer = 0
        self._last_action = 0
        self._total_teleports = 0
        self._step_count = 0
        self._episode_reward = 0.0
        self._prev_departed = 0
        self._reward_components = {}

    # ── Gymnasium API ──────────────────────────────────────────────────────────

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._close_sumo()

        sumo_binary = "sumo-gui" if self.use_gui else "sumo"
        sumo_cmd = [
            sumo_binary,
            "-c", self.cfg_file,
            "--no-warnings",
            "--no-step-log",
            "--random", str(self.seed_val),
            "--time-to-teleport", "300",
            "--collision.action", "warn",
        ]
        traci.start(sumo_cmd)
        self._sumo_running = True

        self._phase_idx = 0
        self._elapsed_green = 0
        self._in_transition = False
        self._transition_timer = 0
        self._last_action = 0
        self._step_count = 0
        self._episode_reward = 0.0
        self._prev_departed = traci.simulation.getDepartedNumber()
        self._total_teleports = 0

        # Set initial phase
        traci.trafficlight.setPhase(TL_ID, PHASES[self._phase_idx])
        traci.simulationStep()

        obs = self._get_obs()
        info = {}
        return obs, info

    def step(self, action):
        assert self._sumo_running, "Call reset() first."

        self._last_action = action
        reward = 0.0
        terminated = False
        truncated = False

        if self._in_transition:
            # Mid-transition: just advance sim, ignore action
            traci.simulationStep()
            self._transition_timer -= 1
            if self._transition_timer <= 0:
                self._in_transition = False
                traci.trafficlight.setPhase(TL_ID, PHASES[self._phase_idx])
        else:
            if action == 1 and self._elapsed_green >= MIN_GREEN:
                # Switch: yellow → all-red → next green
                self._phase_idx = (self._phase_idx + 1) % len(PHASES)
                # Set yellow phase (phase 1 or 3)
                yellow_phase = PHASES[self._phase_idx - 1] + 1
                traci.trafficlight.setPhase(TL_ID, yellow_phase)
                self._in_transition = True
                self._transition_timer = YELLOW_DURATION + ALL_RED_DURATION
                self._elapsed_green = 0
                traci.simulationStep()
                self._transition_timer -= 1
            else:
                # Keep current phase (or forced keep if min-green not met)
                if self._elapsed_green >= MAX_GREEN:
                    # Force switch at max green
                    self._phase_idx = (self._phase_idx + 1) % len(PHASES)
                    yellow_phase = PHASES[self._phase_idx - 1] + 1
                    traci.trafficlight.setPhase(TL_ID, yellow_phase)
                    self._in_transition = True
                    self._transition_timer = YELLOW_DURATION + ALL_RED_DURATION
                    self._elapsed_green = 0
                    traci.simulationStep()
                    self._transition_timer -= 1
                else:
                    traci.simulationStep()
                    self._elapsed_green += self.sim_step

        self._step_count += 1

        # Compute reward
        reward = self._compute_reward(action)
        self._episode_reward += reward

        obs = self._get_obs()

        # Check termination
        sim_time = traci.simulation.getTime()
        if sim_time >= 3600 or traci.simulation.getMinExpectedNumber() == 0:
            terminated = True

        info = {
            "step": self._step_count,
            "sim_time": sim_time,
            "episode_reward": self._episode_reward,
            **self._reward_components,
        }

        return obs, reward, terminated, truncated, info

    def close(self):
        self._close_sumo()

    # ── Observation ────────────────────────────────────────────────────────────

    def _get_obs(self):
        obs = []
        for direction, lanes in APPROACH_LANES.items():
            queue = sum(traci.lane.getLastStepHaltingNumber(l) for l in lanes)
            cum_wait = sum(traci.lane.getWaitingTime(l) for l in lanes)
            max_wait = max((traci.lane.getWaitingTime(l) for l in lanes), default=0)
            occupancy = np.mean([traci.lane.getLastStepOccupancy(l) for l in lanes])
            mean_speed = np.mean([traci.lane.getLastStepMeanSpeed(l) for l in lanes])

            obs.extend([
                np.clip(queue / 20.0, 0, 1),
                np.clip(cum_wait / 300.0, 0, 1),
                np.clip(max_wait / 120.0, 0, 1),
                np.clip(occupancy, 0, 1),
                np.clip(mean_speed / 13.89, 0, 1),
            ])

        # Global features
        sim_time = traci.simulation.getTime()
        obs.extend([
            self._phase_idx / (len(PHASES) - 1 + 1e-6),
            np.clip(self._elapsed_green / MAX_GREEN, 0, 1),
            np.clip((MIN_GREEN - self._elapsed_green) / MIN_GREEN, 0, 1),
            np.clip(sim_time / 3600.0, 0, 1),
        ])

        return np.array(obs, dtype=np.float32)

    # ── Reward ────────────────────────────────────────────────────────────────

    def _compute_reward(self, action):
        # Queue penalty
        total_queue = sum(
            traci.lane.getLastStepHaltingNumber(l) for l in ALL_LANES
        )
        queue_penalty = -0.4 * np.clip(total_queue / 40.0, 0, 1)

        # Delay/wait penalty
        total_wait = sum(
            traci.lane.getWaitingTime(l) for l in ALL_LANES
        )
        wait_penalty = -0.3 * np.clip(total_wait / 400.0, 0, 1)

        # Throughput bonus
        departed = traci.simulation.getDepartedNumber()
        throughput_bonus = 0.2 * np.clip(departed / 5.0, 0, 1)

        # Fairness penalty — punish starvation on any approach
        max_waits = [
            max((traci.lane.getWaitingTime(l) for l in lanes), default=0)
            for lanes in APPROACH_LANES.values()
        ]
        fairness_penalty = -0.05 * np.clip(max(max_waits) / 120.0, 0, 1)

        # Switch penalty — discourage excessive switching
        switch_penalty = -0.05 if (action == 1 and self._elapsed_green < MIN_GREEN + 5) else 0.0

        reward = (queue_penalty + wait_penalty + throughput_bonus
                  + fairness_penalty + switch_penalty)

        self._reward_components = {
            "r_queue": queue_penalty,
            "r_wait": wait_penalty,
            "r_throughput": throughput_bonus,
            "r_fairness": fairness_penalty,
            "r_switch": switch_penalty,
            "total_queue": total_queue,
            "total_wait": total_wait,
        }
        return float(reward)

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _close_sumo(self):
        if self._sumo_running:
            try:
                traci.close()
            except Exception:
                pass
            self._sumo_running = False
