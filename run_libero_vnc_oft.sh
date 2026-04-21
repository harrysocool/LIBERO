#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 选择 python 解释器
if [[ -x "/home/amd/miniforge3/envs/therock-rocm7p13/bin/python" ]]; then
  PYTHON_BIN="/home/amd/miniforge3/envs/therock-rocm7p13/bin/python"
else
  PYTHON_BIN="python"
fi

PID_FILE="$ROOT_DIR/.run_libero_vnc_oft.pid"
LOG_DIR="$ROOT_DIR/logs"
LOG_FILE="$LOG_DIR/libero_vnc_oft.log"
mkdir -p "$LOG_DIR"

# 参数（可用环境变量覆盖）
MODEL_PATH="${MODEL_PATH:-/home/amd/project/openvla_projs/models/openvla-7b-oft-finetuned-libero-spatial}"
UNNORM_KEY="${UNNORM_KEY:-bridge_orig}"
INSTRUCTION="${INSTRUCTION:-}"
TASK_IDX="${TASK_IDX:-0}"
INIT_IDX="${INIT_IDX:-0}"
RESOLUTION="${RESOLUTION:-256}"
MAX_STEPS="${MAX_STEPS:-100}"
WARMUP_STEPS="${WARMUP_STEPS:-5}"
CHUNK_K="${CHUNK_K:-8}"
EXEC_N="${EXEC_N:-8}"
USE_PROPRIO="${USE_PROPRIO:-1}"
WAIT_KEY_MS="${WAIT_KEY_MS:-1}"
HUD_DISPLAY="${HUD_DISPLAY:-:2}"
QUIET_QT="${QUIET_QT:-1}"
# 动作后处理与映射（与标准 VLA 对齐）
POS_SCALE="${POS_SCALE:-1.0}"
ROT_SCALE="${ROT_SCALE:-1.0}"
FREEZE_GRIPPER="${FREEZE_GRIPPER:-0}"
SMOOTH_ALPHA="${SMOOTH_ALPHA:-0.0}"
SMOOTH_GRIPPER="${SMOOTH_GRIPPER:-0}"
NORMALIZE_GRIPPER_TO_ENV="${NORMALIZE_GRIPPER_TO_ENV:-1}"
BINARIZE_GRIPPER="${BINARIZE_GRIPPER:-1}"
INVERT_GRIPPER="${INVERT_GRIPPER:-1}"
USE_WRIST="${USE_WRIST:-1}"
FORCE_BINS="${FORCE_BINS:-0}"
NO_CHUNK="${NO_CHUNK:-0}"

# Benchmark-aligned image/proprio defaults
ROTATE_180="${ROTATE_180:-1}"
CENTER_CROP="${CENTER_CROP:-1}"

# ROCm 性能相关环境变量
export HIPBLASLT_TUNING_OVERRIDE_FILE="${HIPBLASLT_TUNING_OVERRIDE_FILE:-/home/amd/project/openvla_projs/profile/tuning_override/tuning.txt}"
export PYTORCH_TUNABLEOP_ENABLED="${PYTORCH_TUNABLEOP_ENABLED:-1}"
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL="${TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL:-1}"

# 让本地 prismatic 可导入：先使用轻量运行时 shim，避免训练依赖
PRISMATIC_RUNTIME_SRC="${PRISMATIC_RUNTIME_SRC:-/home/amd/project/openvla_projs/prismatic_runtime}"
if [[ -d "$PRISMATIC_RUNTIME_SRC/prismatic" ]]; then
  export PYTHONPATH="$PRISMATIC_RUNTIME_SRC:${PYTHONPATH:-}"
fi

# 可选：降低 Qt/OpenCV 在 VNC 下的噪声日志
if [[ "$QUIET_QT" == "1" ]]; then
  export QT_LOGGING_RULES='*.warning=false;qt.qpa.*=false'
  export OPENCV_LOG_LEVEL=ERROR
fi

# 启动 TurboVNC 会话（若已启用则跳过重启）
start_vnc_display() {
  local disp="$1"
  local geometry="${2:-1280x960}"
  local xstartup="${3:-/home/amd/.vnc/xstartup}"
  if command -v /opt/TurboVNC/bin/vncserver >/dev/null 2>&1; then
    if /opt/TurboVNC/bin/vncserver -list 2>/dev/null | grep -q ":${disp}"; then
      echo "TurboVNC display :${disp} already running, skip restart"
    else
      /opt/TurboVNC/bin/vncserver ":${disp}" -geometry "${geometry}" -xstartup "${xstartup}" -depth 16 -economictranslate || true
    fi
  else
    if vncserver -list 2>/dev/null | grep -q ":${disp}"; then
      echo "vncserver display :${disp} already running, skip restart"
    else
      vncserver ":${disp}" -geometry "${geometry}" -xstartup "${xstartup}" -depth 16 || true
    fi
  fi
}

# 我们仅需要 HUD 显示即可（OpenCV 窗口），默认启动 :2
start_vnc_display 2

if [[ -f "$PID_FILE" ]]; then
  OLD_PID="$(cat "$PID_FILE")"
  if kill -0 "$OLD_PID" 2>/dev/null; then
    echo "Already running with PID $OLD_PID"
    exit 1
  fi
  rm -f "$PID_FILE"
fi

# 设置显示到 HUD VNC
export DISPLAY="$HUD_DISPLAY"

CMD=(
  "$PYTHON_BIN" "$ROOT_DIR/run_libero_openvla_oft.py"
  --model "$MODEL_PATH"
  --unnorm_key "$UNNORM_KEY"
  --resolution "$RESOLUTION"
  --max_steps "$MAX_STEPS"
  --warmup_steps "$WARMUP_STEPS"
  --chunk_k "$CHUNK_K"
  --exec_n "$EXEC_N"
  --use_proprio "$USE_PROPRIO"
  --use_wrist "$USE_WRIST"
  --force_bins "$FORCE_BINS"
  --show_hud
  --wait_key_ms "$WAIT_KEY_MS"
  --task_idx "$TASK_IDX"
  --init_idx "$INIT_IDX"
  --pos_scale "$POS_SCALE"
  --rot_scale "$ROT_SCALE"
  --smooth_alpha "$SMOOTH_ALPHA"
)
if [[ "${FREEZE_GRIPPER}" == "1" ]]; then
  CMD+=(--freeze_gripper)
fi
if [[ "${SMOOTH_GRIPPER}" == "1" ]]; then
  CMD+=(--smooth_gripper)
fi
if [[ "${ROTATE_180}" == "1" ]]; then
  CMD+=(--rotate_180)
fi
if [[ "${CENTER_CROP}" == "1" ]]; then
  CMD+=(--center_crop)
fi
if [[ "${NO_CHUNK}" == "1" ]]; then
  CMD+=(--no_chunk)
fi
if [[ -n "$INSTRUCTION" ]]; then
  CMD+=(--instruction "$INSTRUCTION")
fi

# 前台运行，便于实时观察日志
echo "Running OFT HUD in foreground on DISPLAY=$DISPLAY; logs also saved to $LOG_FILE"
"${CMD[@]}" 2>&1 | tee "$LOG_FILE"

# 进程前台运行，$! 不可用；仅在 nohup 模式记录 PID
if [[ -n "${NOHUP_MODE:-}" ]]; then
  echo $! > "$PID_FILE" || true
fi

echo "OFT session finished or terminated. Log: $LOG_FILE"
