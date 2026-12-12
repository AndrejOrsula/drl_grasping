#!/usr/bin/env python3
"""GPU demo: step a drl_grasping octree environment with the paper's TQC OctreeCnnPolicy on CUDA.

Builds TQC with `OctreeCnnPolicy` and the exact `policy_kwargs` of `hyperparams/tqc.yml` for the
environment, on `cuda`, and acts with `policy.predict` (O-CNN octree feature extractor + actor),
i.e. inference only: NO training (learning_starts is never reached, buffer_size=1). The weights
are randomly initialised (the released pretrained agents are incompatible with v2.0.0), so the
behaviour is not the trained one; what is verified is the full observation -> octree -> O-CNN on
GPU -> action loop, with the camera rendered by ogre2 on the GPU (see run_demo_gpu.bash).

PASS: all episodes finished, finite rewards, observations inside the observation space, the policy
ran on a CUDA device and produced actions inside the action space.
"""

import argparse
import os
import sys
import time

import gym
import numpy as np
import torch as th
import yaml

from drl_grasping.utils.utils import ALGOS, StoreDict

from drl_grasping import envs as drl_grasping_envs  # noqa: F401  isort:skip


def main(args) -> int:
    if not th.cuda.is_available():
        print(
            "[gpu-demo] RESULT: FAIL (no CUDA device visible; run with --gpus all)",
            flush=True,
        )
        return 1
    print(
        f"[gpu-demo] torch {th.__version__} on {th.cuda.get_device_name(0)}", flush=True
    )

    hp_file = os.path.join(
        os.path.dirname(drl_grasping_envs.__file__),
        "..",
        "..",
        "hyperparams",
        "tqc.yml",
    )
    if not os.path.exists(hp_file):  # installed share/ layout
        hp_file = "/root/ws/src/drl_grasping/hyperparams/tqc.yml"
    hp = yaml.safe_load(open(hp_file))[args.env]
    policy_kwargs = dict(hp["policy_kwargs"])
    print(f"[gpu-demo] policy={hp['policy']} policy_kwargs={policy_kwargs}", flush=True)

    env = gym.make(args.env, **(args.env_kwargs or {}))
    env.seed(args.seed)
    model = ALGOS["tqc"](
        hp["policy"],
        env,
        policy_kwargs=policy_kwargs,
        buffer_size=1,
        learning_starts=10**9,
        device="cuda",
        seed=args.seed,
        verbose=0,
    )
    policy = model.policy
    policy.set_training_mode(False)
    n_params = sum(p.numel() for p in policy.parameters())
    print(
        f"[gpu-demo] policy on {policy.device}, {n_params} parameters "
        f"(features extractor: {type(policy.actor.features_extractor).__name__})",
        flush=True,
    )

    failures, total_steps, infer_t, returns = [], 0, [], []
    t_loop = time.time()
    for episode in range(args.n_episodes):
        obs = env.reset()
        done, step, ep_ret, t_ep = False, 0, 0.0, time.time()
        while not done:
            t0 = time.time()
            action, _ = policy.predict(obs[None], deterministic=True)
            th.cuda.synchronize()
            infer_t.append(time.time() - t0)
            action = action[0]
            if not env.action_space.contains(action.astype(env.action_space.dtype)):
                failures.append(f"ep{episode} step{step}: action outside action_space")
            obs, reward, done, info = env.step(action)
            if not np.isfinite(reward):
                failures.append(f"ep{episode} step{step}: non-finite reward")
            if not env.observation_space.contains(obs):
                failures.append(
                    f"ep{episode} step{step}: observation outside observation_space"
                )
            ep_ret += reward
            step += 1
            if step % args.log_every == 0 or done:
                print(
                    f"[gpu-demo] ep={episode} step={step} reward={reward:+.4f} return={ep_ret:+.4f} "
                    f"action={np.round(action, 3).tolist()} infer={infer_t[-1] * 1e3:.1f}ms",
                    flush=True,
                )
        total_steps += step
        returns.append(ep_ret)
        wall = time.time() - t_ep
        print(
            f"[gpu-demo] EPISODE {episode} DONE steps={step} return={ep_ret:+.4f} "
            f"success={bool(info.get('is_success', False))} rate={step / max(wall, 1e-6):.2f} steps/s",
            flush=True,
        )

    loop_wall = time.time() - t_loop
    env.close()
    try:
        import rclpy

        if rclpy.ok():
            rclpy.shutdown()
    except Exception:
        pass
    it = np.array(infer_t[1:] or infer_t) * 1e3
    print(
        f"[gpu-demo] SUMMARY env={args.env} steps={total_steps} mean_return={np.mean(returns):+.4f} "
        f"rate={total_steps / max(loop_wall, 1e-6):.2f} steps/s policy_inference median={np.median(it):.1f}ms "
        f"p95={np.percentile(it, 95):.1f}ms cuda_max_mem={th.cuda.max_memory_allocated() / 2**20:.0f}MiB",
        flush=True,
    )
    if total_steps == 0:
        failures.append("no steps executed")
    if failures:
        for f in failures[:20]:
            print(f"[gpu-demo] problem: {f}", flush=True)
        print(f"[gpu-demo] RESULT: FAIL ({len(failures)} problems)", flush=True)
        return 1
    print("[gpu-demo] RESULT: PASS", flush=True)
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="Grasp-Octree-Gazebo-v0")
    p.add_argument("--env-kwargs", type=str, nargs="+", action=StoreDict, default={})
    p.add_argument("-n", "--n-episodes", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=10)
    args, _ = p.parse_known_args()
    sys.exit(main(args))
