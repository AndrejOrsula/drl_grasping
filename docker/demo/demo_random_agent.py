#!/usr/bin/env python3
"""Headless end-to-end demo: step a drl_grasping Gazebo environment with random actions.

Same idea as `scripts/random_agent.py` (used by `random_agent.launch.py`), but it logs
per-step progress (reward, success flag, observation summary, step rate) so that a run
can be verified from the console without a display, and it ends with a PASS/FAIL line.

PASS criteria: all requested episodes finished, every step returned a finite reward and
an observation contained in the observation space, and the mean step rate is > 0.
The process exit code is 0 on PASS and 1 on FAIL.
"""

import argparse
import sys
import time

import gym
import numpy as np

from drl_grasping.utils.utils import StoreDict, str2bool

# Registers all drl_grasping environments (must be imported before gym.make, and it also
# imports open3d/stable_baselines3 before gym_ignition as the package requires)
from drl_grasping import envs as drl_grasping_envs  # noqa: F401  isort:skip


def describe(observation) -> str:
    """Short human-readable summary of an observation."""
    obs = np.asarray(observation)
    if obs.ndim == 1 and obs.size == 6:
        # Reach-v0: [ee_xyz, target_xyz]
        dist = np.linalg.norm(obs[:3] - obs[3:])
        return f"ee={np.round(obs[:3], 3).tolist()} target={np.round(obs[3:], 3).tolist()} dist={dist:.3f}"
    if obs.ndim == 1 and obs.size == 13:
        # Grasp-v0 / GraspPlanetary-v0: [gripper, ee_xyz, ee_rot6d, nearest_object_xyz]
        dist = np.linalg.norm(obs[1:4] - obs[10:13])
        return (
            f"gripper={obs[0]:+.0f} ee={np.round(obs[1:4], 3).tolist()} "
            f"obj={np.round(obs[10:13], 3).tolist()} dist={dist:.3f}"
        )
    return (
        f"obs shape={obs.shape} dtype={obs.dtype} nonzero={int(np.count_nonzero(obs))}"
    )


def main(args) -> int:
    print(f"[demo] creating env {args.env} kwargs={args.env_kwargs}", flush=True)
    t0 = time.time()
    env = gym.make(args.env, **(args.env_kwargs or {}))
    env.seed(args.seed)
    env.action_space.seed(args.seed)
    print(
        f"[demo] env ready in {time.time() - t0:.1f}s\n"
        f"[demo] action_space={env.action_space}\n"
        f"[demo] observation_space={type(env.observation_space).__name__}"
        f"{env.observation_space.shape} {env.observation_space.dtype}",
        flush=True,
    )

    failures = []
    total_steps, n_success, returns = 0, 0, []
    t_loop = time.time()
    for episode in range(args.n_episodes):
        t_reset = time.time()
        observation = env.reset()
        print(
            f"[demo] RESET episode={episode} ({time.time() - t_reset:.1f}s): {describe(observation)}",
            flush=True,
        )
        if not env.observation_space.contains(observation):
            failures.append(f"ep{episode}: reset observation outside observation_space")
        done, step, episode_reward, info, t_ep = False, 0, 0.0, {}, time.time()
        while not done:
            if args.render:
                env.render("human")
            action = env.action_space.sample()
            observation, reward, done, info = env.step(action)
            if not np.isfinite(reward):
                failures.append(f"ep{episode} step{step}: non-finite reward {reward}")
            if not env.observation_space.contains(observation):
                failures.append(
                    f"ep{episode} step{step}: observation outside observation_space"
                )
            episode_reward += reward
            step += 1
            if step % args.log_every == 0 or done:
                print(
                    f"[demo] ep={episode} step={step} reward={reward:+.4f} "
                    f"return={episode_reward:+.4f} {describe(observation)}",
                    flush=True,
                )
        wall = time.time() - t_ep
        # Grasp/GraspPlanetary report `is_success` via their curriculum; Reach has no such
        # flag but terminates early (before the TimeLimit) when the target is reached
        if "is_success" in info:
            success = bool(info["is_success"])
        else:
            success = not info.get("TimeLimit.truncated", False)
        n_success += int(success)
        total_steps += step
        returns.append(episode_reward)
        print(
            f"[demo] EPISODE {episode} DONE steps={step} return={episode_reward:+.4f} "
            f"success={success} wall={wall:.1f}s rate={step / max(wall, 1e-6):.2f} steps/s",
            flush=True,
        )

    loop_wall = time.time() - t_loop
    env.close()
    # Shut down the ROS 2 context of the task node (avoids executor-thread noise at exit)
    try:
        import rclpy

        if rclpy.ok():
            rclpy.shutdown()
    except Exception:
        pass
    rate = total_steps / max(loop_wall, 1e-6)
    print(
        f"[demo] SUMMARY env={args.env} episodes={args.n_episodes} steps={total_steps} "
        f"successes={n_success} mean_return={np.mean(returns):+.4f} "
        f"wall={loop_wall:.1f}s rate={rate:.2f} steps/s",
        flush=True,
    )
    if total_steps == 0 or rate <= 0.0:
        failures.append("no steps executed")
    if failures:
        for f in failures[:20]:
            print(f"[demo] problem: {f}", flush=True)
        print(f"[demo] RESULT: FAIL ({len(failures)} problems)", flush=True)
        return 1
    print("[demo] RESULT: PASS", flush=True)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", type=str, default="Grasp-Octree-Gazebo-v0")
    parser.add_argument(
        "--env-kwargs", type=str, nargs="+", action=StoreDict, default={}
    )
    parser.add_argument("-n", "--n-episodes", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--render", type=str2bool, default=False)
    # Unknown args (e.g. `--ros-args ...`) are ignored, like in scripts/random_agent.py
    args, _ = parser.parse_known_args()
    sys.exit(main(args))
