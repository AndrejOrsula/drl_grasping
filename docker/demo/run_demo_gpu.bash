#!/usr/bin/env bash
#### GPU variant of run_demo.bash (image built from docker/Dockerfile.gpu, run with --gpus all).
#### ogre2 (camera -> octree observations) renders on the NVIDIA GPU with no host X server:
#### an Xvfb display provides the X connection, and VirtualGL's EGL back end (VGL_DISPLAY=egl)
#### intercepts GLX and renders through the NVIDIA EGL driver. The agent is demo_policy_agent.py
#### (TQC OctreeCnnPolicy on CUDA, inference only) unless DEMO_AGENT says otherwise.
set -u
LOG_DIR="${DEMO_LOG_DIR:-/tmp/drl_grasping_demo}"
mkdir -p "${LOG_DIR}"
Xvfb :99 -screen 0 1280x1024x24 +extension GLX +render -noreset >"${LOG_DIR}/xvfb.log" 2>&1 &
XVFB_PID=$!
trap 'kill ${XVFB_PID} 2>/dev/null' EXIT
sleep 2
export DISPLAY=:99 DEMO_XVFB=0 LIBGL_ALWAYS_SOFTWARE=0
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
export __GLX_VENDOR_LIBRARY_NAME=mesa # GLX of Xvfb itself; VirtualGL takes over the app's GLX calls
export VGL_DISPLAY="${VGL_DISPLAY:-egl}"
export DEMO_AGENT="${DEMO_AGENT:-demo_policy_agent.py}"
echo "[run_demo_gpu] $(nvidia-smi --query-gpu=name,driver_version,memory.used --format=csv,noheader 2>/dev/null || echo 'nvidia-smi not available')"
echo "[run_demo_gpu] OpenGL through VirtualGL: $(vglrun -d "${VGL_DISPLAY}" glxinfo -B 2>&1 | grep -E 'renderer string' | sed 's/^ *//')"
exec vglrun -d "${VGL_DISPLAY}" "$(dirname "$(readlink -f "$0")")/run_demo.bash"
