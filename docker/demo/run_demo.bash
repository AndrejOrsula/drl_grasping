#!/usr/bin/env bash
#### Headless (CPU-only) ROS 2 demo of drl_grasping; mirrors `random_agent.launch.py`.
#### 1. Launches the ROS 2 side of the simulation (`launch/sim/sim.launch.py`: MoveIt 2
####    move_group, ros_ign_bridge for /clock, static TF) in the background.
#### 2. Runs `demo_random_agent.py`, which creates the Gazebo environment in-process
####    (gym-ignition) and steps it with random actions, logging rewards/success per step,
####    and prints `[demo] RESULT: PASS|FAIL` (exit code 0|1).
#### 3. Samples ROS 2 topic rates (/clock, /joint_states) while the agent runs.
#### Must be run inside the drl_grasping image, through its entrypoint (sources the workspace,
#### configures CycloneDDS and IGN_PARTITION).
#### Configuration via environment variables (defaults in brackets):
####   DEMO_ENV [Grasp-Octree-Gazebo-v0]  DEMO_ROBOT [panda]  DEMO_EPISODES [2]  DEMO_SEED [42]
####   DEMO_LOG_EVERY [10]  DEMO_TIMEOUT [900] (seconds, agent is killed -> FAIL)
####   DEMO_GUI [0] (1 = RViz 2 + Gazebo GUI client, needs DISPLAY / X11 socket)
####   DEMO_XVFB [auto] (1 = run inside a virtual X server so that ogre2 camera sensors can
####                     render on the CPU; auto = only for camera/octree envs and no DISPLAY)
####   DEMO_AGENT [demo_random_agent.py] (demo_policy_agent.py = TQC OctreeCnnPolicy on CUDA, see run_demo_gpu.bash)
####   DEMO_LOG_LEVEL [warn] (log level of the ROS 2 nodes)  DEMO_LOG_DIR [/tmp/drl_grasping_demo]
set -u

ENV_ID="${DEMO_ENV:-Grasp-Octree-Gazebo-v0}"
ROBOT="${DEMO_ROBOT:-panda}"
EPISODES="${DEMO_EPISODES:-2}"
SEED="${DEMO_SEED:-42}"
LOG_EVERY="${DEMO_LOG_EVERY:-10}"
TIMEOUT="${DEMO_TIMEOUT:-900}"
GUI="${DEMO_GUI:-0}"
XVFB="${DEMO_XVFB:-auto}"
LOG_LEVEL="${DEMO_LOG_LEVEL:-warn}"
AGENT="${DEMO_AGENT:-demo_random_agent.py}"
SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" &>/dev/null && pwd)"
LOG_DIR="${DEMO_LOG_DIR:-/tmp/drl_grasping_demo}"
mkdir -p "${LOG_DIR}"

if [[ "${GUI}" == "1" ]]; then
    ENABLE_RVIZ=true
    RENDER=true
else
    ENABLE_RVIZ=false
    RENDER=false
fi

## Camera-based observations (images/octrees) need the ogre2 render engine of the Sensors
## system. Without a GPU, provide an X server (Xvfb) and let Mesa render on the CPU (llvmpipe).
if [[ "${XVFB}" == "auto" ]]; then
    if [[ "${ENV_ID}" =~ (Image|Octree) && -z "${DISPLAY:-}" ]]; then XVFB=1; else XVFB=0; fi
fi
export LIBGL_ALWAYS_SOFTWARE="${LIBGL_ALWAYS_SOFTWARE:-1}"
export __GLX_VENDOR_LIBRARY_NAME="${__GLX_VENDOR_LIBRARY_NAME:-mesa}"
export __EGL_VENDOR_LIBRARY_FILENAMES="${__EGL_VENDOR_LIBRARY_FILENAMES:-/usr/share/glvnd/egl_vendor.d/50_mesa.json}"

echo "[run_demo] ROS_DISTRO=${ROS_DISTRO} RMW=${RMW_IMPLEMENTATION:-default} ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-0} IGN_PARTITION=${IGN_PARTITION:-}"
echo "[run_demo] env=${ENV_ID} robot=${ROBOT} episodes=${EPISODES} seed=${SEED} gui=${GUI} xvfb=${XVFB} timeout=${TIMEOUT}s"

PIDS=()
cleanup() {
    for pid in "${PIDS[@]}"; do
        kill -INT "${pid}" 2>/dev/null
    done
    sleep 2
    for pid in "${PIDS[@]}"; do
        kill -KILL "${pid}" 2>/dev/null
    done
    # Gazebo servers spawned by gym-ignition / launch may outlive their parents
    pkill -KILL -f "ign gazebo" 2>/dev/null
    pkill -KILL -f "move_group" 2>/dev/null
}
trap cleanup EXIT

if [[ "${XVFB}" == "1" ]]; then
    Xvfb :99 -screen 0 1280x1024x24 +extension GLX +render -noreset >"${LOG_DIR}/xvfb.log" 2>&1 &
    PIDS+=("$!")
    export DISPLAY=:99
    sleep 2
    echo "[run_demo] Xvfb started on ${DISPLAY} (software OpenGL via Mesa llvmpipe)"
fi

## 1. ROS 2 side of the simulation (move_group, bridges, TF)
ros2 launch drl_grasping sim.launch.py \
    robot_model:="${ROBOT}" enable_rviz:="${ENABLE_RVIZ}" use_sim_time:=true log_level:="${LOG_LEVEL}" \
    >"${LOG_DIR}/sim_launch.log" 2>&1 &
PIDS+=("$!")
echo "[run_demo] sim.launch.py started (log: ${LOG_DIR}/sim_launch.log)"

## 3. Topic-rate monitor (runs once the simulation has had time to start)
(
    export PYTHONUNBUFFERED=1 # `ros2 topic hz` output is otherwise block-buffered in the pipe
    sleep "${DEMO_MONITOR_DELAY:-30}"
    for topic in /clock /joint_states; do
        rate=$(timeout 12 ros2 topic hz "${topic}" 2>/dev/null | grep -m1 "average rate" || true)
        echo "[monitor] ${topic}: ${rate:-no messages received}"
    done
    command -v nvidia-smi >/dev/null && echo "[monitor] gpu: $(nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv,noheader)"
    echo "[monitor] nodes: $(ros2 node list 2>/dev/null | tr '\n' ' ')"
) &
PIDS+=("$!")

## 2. Random agent stepping the Gazebo environment (foreground, bounded by TIMEOUT)
timeout --signal=INT --kill-after=20 "${TIMEOUT}" \
    python3 "${SCRIPT_DIR}/${AGENT}" \
    --env "${ENV_ID}" \
    --env-kwargs "robot_model:\"${ROBOT}\"" \
    --n-episodes "${EPISODES}" \
    --seed "${SEED}" \
    --log-every "${LOG_EVERY}" \
    --render "${RENDER}" \
    --ros-args --log-level "${LOG_LEVEL}" -p use_sim_time:=true
STATUS=$?

if [[ "${STATUS}" -ge 124 ]]; then
    echo "[run_demo] RESULT: FAIL (agent timed out after ${TIMEOUT}s or was killed, status ${STATUS})"
elif [[ "${STATUS}" -ne 0 ]]; then
    echo "[run_demo] RESULT: FAIL (agent exited with status ${STATUS})"
else
    echo "[run_demo] RESULT: PASS"
fi
exit "${STATUS}"
