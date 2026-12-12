# Replication log

```yaml
venue: IROS
year: 2022
repo: AndrejOrsula__drl_grasping
url: https://github.com/AndrejOrsula/drl_grasping
commit: b228354
paper: Learning to Grasp on the Moon from 3D Octree Observations with Deep Reinforcement Learning
languages: Python, C++ (ament_cmake)
ros: ROS 2 Galactic
upstream_docker: prebuilt image andrejorsula/drl_grasping:2.0.0 (Dockerfile + .docker/ kept); ROS apt key in it expired
replication_files: docker/Dockerfile.demo, docker/Dockerfile.gpu, docker/demo/run_demo.bash, docker/demo/run_demo_gpu.bash, docker/demo/demo_random_agent.py, docker/demo/demo_policy_agent.py
base_image: andrejorsula/drl_grasping:2.0.0
gpu_required: "optional (CPU demo with Mesa llvmpipe + Xvfb; GPU demo verified on RTX 3090: ogre2 via VirtualGL/EGL, TQC policy on CUDA)"
data: bundled in the prebuilt image (model datasets)
demo: "CPU: random agent in Grasp-Octree-Gazebo-v0 (Panda, Ignition Fortress + MoveIt 2), 2 episodes x 100 steps; GPU: same env, actions from the TQC OctreeCnnPolicy (paper hyperparameters, random weights) on CUDA, camera rendered on the GPU; prints RESULT: PASS|FAIL"
run_command: docker build -f docker/Dockerfile.demo -t drl_grasping:demo . && docker build -f docker/Dockerfile.gpu -t drl_grasping:gpu . && docker run --rm --name dg_gpu --gpus all -e ROS_DOMAIN_ID=24 --shm-size=1g drl_grasping:gpu
result: success
result_detail: "CPU demo passes (replication notes); GPU demo re-run 2026-12-04 on RTX 3090: OpenGL renderer NVIDIA via VirtualGL, policy on cuda:0 (3.98M params), 200 steps at 2.0 steps/s, inference median 28 ms, RESULT: PASS; training not replicated (out of scope)"
fixes: "apt-get must skip sources.list.d (expired ROS key in upstream image); Mesa/Xvfb layer for ogre2 rendering without GPU; GPU: VirtualGL EGL back end for headless ogre2 (gym-ignition cannot pass --headless-rendering)"
image_size: 25.2 GB (upstream 2.0.0; demo and gpu layers add < 0.1 GB)
build_minutes: ~2 (on top of the pulled upstream image)
work_minutes: GPU part ~45
date: "2026-12-04"
```

## Summary

Replicated before this log series started (reference replication no. 1). This log was reconstructed on 2026-12-04 from the files the replication left in the repository (`docker/`); the image is not present on the current host, so the demo was not re-run here.

## Repository

ROS 2 Galactic package with Gym environments (Reach, Grasp, GraspPlanetary) in Ignition Gazebo Fortress via gym-ignition, MoveIt 2 control, octree/image observations, SB3 agents (TD3/SAC/TQC).

## Steps

1. Used the upstream prebuilt image `andrejorsula/drl_grasping:2.0.0` (building the upstream Dockerfile needs a private GitLab token for some assets).
1. Added `docker/Dockerfile.demo`: overlays the local checkout, rebuilds only `drl_grasping`, adds Mesa + Xvfb; skips `sources.list.d` in `apt-get` because the ROS key expired.
1. Added `docker/demo/run_demo.bash` (starts `sim.launch.py` and the random agent) and `demo_random_agent.py` (per-step logging, PASS/FAIL).

## GPU re-run (2026-12-04, RTX 3090, driver 595)

The user asked to check the replication with the GPU on the current host.

1. Pulled `andrejorsula/drl_grasping:2.0.0` (25.2 GB; one `docker pull` failed on a DNS timeout, a retry through `docker run` completed it) and rebuilt `drl_grasping:demo` from `docker/Dockerfile.demo` (~2 min).
1. Checked the image: torch 1.10.1+cu113 sees the RTX 3090 with `--gpus all`; Ignition Gazebo 6.9.0, ign-rendering 6.3.1. The host X server belongs to the login screen (gdm), so a host display cannot be used. Fortress has server-side headless (EGL) rendering, but only through the server config, which gym-ignition creates itself.
1. Added `docker/Dockerfile.gpu`: VirtualGL 3.1.1 on top of the demo image, CPU-only env defaults undone, `NVIDIA_DRIVER_CAPABILITIES=all`. `docker/demo/run_demo_gpu.bash` starts Xvfb and runs `run_demo.bash` under `vglrun -d egl`: ogre2's GLX calls are rendered by the NVIDIA EGL driver.
1. Added `docker/demo/demo_policy_agent.py`: builds TQC with `OctreeCnnPolicy` and the `hyperparams/tqc.yml` policy_kwargs for the env on `cuda`, and acts with `policy.predict` (O-CNN feature extractor + actor). Inference only, random weights: no training was run (out of scope), and the released pretrained agents do not fit v2.0.0. `run_demo.bash` got a `DEMO_AGENT` option and a GPU line in its monitor.
1. Ran it once; it passed at the first attempt.

```
[run_demo_gpu] OpenGL through VirtualGL: OpenGL renderer string: NVIDIA GeForce RTX 3090/PCIe/SSE2
[gpu-demo] torch 1.10.1+cu113 on NVIDIA GeForce RTX 3090
[gpu-demo] policy on cuda:0, 3976750 parameters (features extractor: OctreeCnnFeaturesExtractor)
[monitor] /clock: average rate: 354.055
[monitor] /joint_states: average rate: 167.214
[monitor] gpu: NVIDIA GeForce RTX 3090, 1 %, 3017 MiB
[gpu-demo] EPISODE 0 DONE steps=100 return=-0.5000 success=False rate=2.34 steps/s
[gpu-demo] EPISODE 1 DONE steps=100 return=-0.5000 success=False rate=2.12 steps/s
[gpu-demo] SUMMARY env=Grasp-Octree-Gazebo-v0 steps=200 mean_return=-0.5000 rate=2.04 steps/s policy_inference median=28.3ms p95=46.0ms cuda_max_mem=18MiB
[gpu-demo] RESULT: PASS
```

The untrained policy outputs nearly constant actions, so no grasp succeeds (return -0.5 = 100 steps x -0.005 per-step penalty): this checks the pipeline, not the paper's success rates, which need training.

## Result

Random agent episodes complete in `Grasp-Octree-Gazebo-v0` with octree observations rendered on CPU; `[demo] RESULT: PASS`.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/AndrejOrsula__drl_grasping.git
cd AndrejOrsula__drl_grasping
```

Then see `run_command` above and the headers of `docker/Dockerfile.demo` (CPU) and `docker/Dockerfile.gpu` (GPU).

## Limitations / notes

Training (the main contribution: DRL agents) and the pretrained agents (submodule incompatible with 2.0.0) were not replicated.

## Comparison with Reproducibility of Robotics Research Papers With ROS 2 (2026)

The paper (Table II, repo status in the companion ROS2Rep repository, checked 2025/07/24) reports drl_grasping as not compiling (Python package version incompatibilities) but executing, because the author ships a prebuilt Docker image. ROS2Rep builds `FROM andrejorsula/drl_grasping` (ROS 2 Galactic) and only runs `ex_random_agent.bash` (random agents) with rocker and `--nvidia --x11`. Its scores are B 3, D 3, E 5, V 2, C 3; the paper highlights it as a case where a prebuilt image rescues a repository that cannot be built.

- **Same approach, same finding:** this replication also starts from `andrejorsula/drl_grasping:2.0.0` rather than building the source, and the pretrained agents (submodule) were found incompatible with that image, another sign of the version drift the paper notes.
- **Fixed or added here:** the upstream image had an expired ROS apt key (apt must skip `sources.list.d`). A CPU path (Mesa llvmpipe and Xvfb) was added so the demo needs no display or GPU, plus a VirtualGL/EGL GPU path on the RTX 3090.
- **Beyond demo-only execution:** besides random agents, the GPU demo runs the TQC OctreeCnnPolicy with the paper's hyperparameters (random weights, 3.98M parameters, CUDA, 28 ms median inference). Training and the paper's learning results were not replicated, so the claims of the paper are still unchecked.
