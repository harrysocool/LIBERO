#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Prefer therock-rocm72 env python if available, fallback to system python
if [[ -x "/home/amd/miniforge3/envs/therock-rocm7p13/bin/python" ]]; then
  PYTHON_BIN="/home/amd/miniforge3/envs/therock-rocm7p13/bin/python"
else
  PYTHON_BIN="python"
fi
PID_FILE="$ROOT_DIR/.run_libero_vnc.pid"
LOG_DIR="$ROOT_DIR/logs"
LOG_FILE="$LOG_DIR/libero_vnc.log"
VNC_PID_DIR="$ROOT_DIR/.vnc_pids"

MODEL_PATH="${MODEL_PATH:-/home/amd/project/openvla_projs/models/openvla-7b-finetuned-libero-spatial}"
TASK_SUITE="${TASK_SUITE:-libero_spatial}"
TASK_ID="${TASK_ID:-0}"
INIT_STATE_ID="${INIT_STATE_ID:-0}"
INSTRUCTION="${INSTRUCTION:-}"
CAMERA_KEY="${CAMERA_KEY:-agentview_image}"
UNNORM_KEY="${UNNORM_KEY:-libero_spatial}"
# Keep the original rollout semantics by default
ACTION_MODE="${ACTION_MODE:-unnorm}"
ROTATE_180="${ROTATE_180:-1}"
CENTER_CROP="${CENTER_CROP:-1}"
CROP_SCALE="${CROP_SCALE:-0.9}"
# Original gripper mapping defaults
NORMALIZE_GRIPPER_TO_ENV="${NORMALIZE_GRIPPER_TO_ENV:-1}"
BINARIZE_GRIPPER="${BINARIZE_GRIPPER:-1}"
INVERT_GRIPPER="${INVERT_GRIPPER:-1}"
RESOLUTION="${RESOLUTION:-224}"
MAX_STEPS="${MAX_STEPS:-100}"
WARMUP_STEPS="${WARMUP_STEPS:-10}"
# Original behavior: no smoothing by default
SMOOTH_ALPHA="${SMOOTH_ALPHA:-0.0}"
SMOOTH_GRIPPER="${SMOOTH_GRIPPER:-0}"
CLIP_POS="${CLIP_POS:-}"
CLIP_ROT="${CLIP_ROT:-}"
# Keep original scales
POS_SCALE="${POS_SCALE:-1.0}"
ROT_SCALE="${ROT_SCALE:-1.0}"
FREEZE_GRIPPER="${FREEZE_GRIPPER:-0}"
HIPBLASLT_TUNING_OVERRIDE_FILE="${HIPBLASLT_TUNING_OVERRIDE_FILE:-/home/amd/project/openvla_projs/profile/tuning_override/tuning.txt}"
PYTORCH_TUNABLEOP_ENABLED="${PYTORCH_TUNABLEOP_ENABLED:-1}"
TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL="${TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL:-1}"
CHUNK_K="${CHUNK_K:-1}"
EXEC_N="${EXEC_N:-1}"
# Optional: path to local openvla-oft source to satisfy `prismatic` imports for OFT models
PRISMATIC_SRC="${PRISMATIC_SRC:-/home/amd/project/openvla_projs/openvla-oft}"
MUJOCO_DISPLAY="${MUJOCO_DISPLAY:-:1}"
HUD_DISPLAY="${HUD_DISPLAY:-:2}"
MUJOCO_CAMERA_NAME="${MUJOCO_CAMERA_NAME:-frontview}"
WAIT_KEY_MS="${WAIT_KEY_MS:-1}"
SLEEP_PER_STEP="${SLEEP_PER_STEP:-0.0}"
MUJOCO_GL="${MUJOCO_GL:-egl}"
# Suppress noisy Qt warnings in logs when enabled
QUIET_QT="${QUIET_QT:-1}"

mkdir -p "$LOG_DIR"
mkdir -p "$VNC_PID_DIR"

export HIPBLASLT_TUNING_OVERRIDE_FILE
export PYTORCH_TUNABLEOP_ENABLED
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL
# Make local prismatic importable if source exists
if [[ -d "$PRISMATIC_SRC/prismatic" ]]; then
  export PYTHONPATH="$PRISMATIC_SRC:${PYTHONPATH:-}"
fi

# Optionally silence Qt / OpenCV warnings that spam logs under VNC
if [[ "$QUIET_QT" == "1" ]]; then
  export QT_LOGGING_RULES='*.warning=false;qt.qpa.*=false'
  export OPENCV_LOG_LEVEL=ERROR
fi

# --- VNC bootstrap via TurboVNC (idempotent: do not kill if already running) ---
start_vnc_display() {
    local disp="$1"
    local geometry="${2:-1200x960}"
    local xstartup="${3:-/home/amd/.vnc/xstartup}"
    if command -v /opt/TurboVNC/bin/vncserver >/dev/null 2>&1; then
        # Check if already running
        if /opt/TurboVNC/bin/vncserver -list 2>/dev/null | grep -q ":${disp}"; then
            echo "TurboVNC display :${disp} already running, skip restart"
        else
            /opt/TurboVNC/bin/vncserver :"${disp}" -geometry "${geometry}" -xstartup "${xstartup}" -depth 16 -economictranslate || true
        fi
    else
        # Fallback: system vncserver
        if vncserver -list 2>/dev/null | grep -q ":${disp}"; then
            echo "vncserver display :${disp} already running, skip restart"
        else
            vncserver :"${disp}" -geometry "${geometry}" -xstartup "${xstartup}" -depth 16 || true
        fi
    fi
}

start_vnc_display 1
start_vnc_display 2

if [[ -f "$PID_FILE" ]]; then
    OLD_PID="$(cat "$PID_FILE")"
    if kill -0 "$OLD_PID" 2>/dev/null; then
        echo "Already running with PID $OLD_PID"
        exit 1
    fi
    rm -f "$PID_FILE"
fi

# Auto-adjust unnorm key for OFT checkpoints if user didn't override (must happen BEFORE building CMD)
if [[ "$MODEL_PATH" == *"openvla-7b-oft-finetuned-libero-spatial"* ]]; then
  if [[ "$UNNORM_KEY" == "libero_spatial" ]]; then
    echo "[run_libero_vnc.sh] Detected OFT model; switching UNNORM_KEY to bridge_orig"
    UNNORM_KEY="bridge_orig"
  fi
fi

CMD=(
    "$PYTHON_BIN" "$ROOT_DIR/run_libero_openvla.py"
    --model "$MODEL_PATH"
    --task_suite "$TASK_SUITE"
    --task_id "$TASK_ID"
    --init_state_id "$INIT_STATE_ID"
    --camera_key "$CAMERA_KEY"
    --action_mode "$ACTION_MODE"
    --unnorm_key "$UNNORM_KEY"
    --resolution "$RESOLUTION"
    --max_steps "$MAX_STEPS"
    --warmup_steps "$WARMUP_STEPS"
    --crop_scale "$CROP_SCALE"
    --smooth_alpha "$SMOOTH_ALPHA"
    --pos_scale "$POS_SCALE"
    --rot_scale "$ROT_SCALE"
    --show_mujoco_window
    --show_hud
    --split_hud_display
    --mujoco_display "$MUJOCO_DISPLAY"
    --hud_display "$HUD_DISPLAY"
    --mujoco_camera_name "$MUJOCO_CAMERA_NAME"
    --wait_key_ms "$WAIT_KEY_MS"
    --sleep_per_step "$SLEEP_PER_STEP"
)

if [[ -n "$INSTRUCTION" ]]; then
    CMD+=(--instruction "$INSTRUCTION")
fi

# Foreground mode (set FOREGROUND=1 to stream logs)
if [[ "${FOREGROUND:-0}" == "1" ]]; then
  echo "Running LIBERO in foreground. Logs will stream and also be saved to $LOG_FILE"
  "${CMD[@]}" 2>&1 | tee "$LOG_FILE"
  exit $?
fi

if [[ "$FREEZE_GRIPPER" == "1" ]]; then
    CMD+=(--freeze_gripper)
fi
if [[ "$SMOOTH_GRIPPER" == "1" ]]; then
    CMD+=(--smooth_gripper)
fi
if [[ "$ROTATE_180" == "1" ]]; then
    CMD+=(--rotate_180)
fi
if [[ "$CENTER_CROP" == "1" ]]; then
    CMD+=(--center_crop)
fi
if [[ "$NORMALIZE_GRIPPER_TO_ENV" == "1" ]]; then
    CMD+=(--normalize_gripper_to_env)
fi
if [[ "$BINARIZE_GRIPPER" == "1" ]]; then
    CMD+=(--binarize_gripper)
fi
if [[ "$INVERT_GRIPPER" == "1" ]]; then
    CMD+=(--invert_gripper)
fi
if [[ -n "$CLIP_POS" ]]; then
    CMD+=(--clip_pos "$CLIP_POS")
fi
if [[ -n "$CLIP_ROT" ]]; then
    CMD+=(--clip_rot "$CLIP_ROT")
fi

nohup "${CMD[@]}" \
    > "$LOG_FILE" 2>&1 &

PID=$!
echo "$PID" > "$PID_FILE"

echo "Started LIBERO VNC session"
echo "PID: $PID"
echo "MuJoCo display: $MUJOCO_DISPLAY"
echo "HUD display: $HUD_DISPLAY"
echo "model: $MODEL_PATH"
echo "unnorm_key: $UNNORM_KEY"
echo "action_mode: $ACTION_MODE"
echo "rotate_180: $ROTATE_180"
echo "center_crop: $CENTER_CROP"
echo "crop_scale: $CROP_SCALE"
echo "normalize_gripper_to_env: $NORMALIZE_GRIPPER_TO_ENV"
echo "binarize_gripper: $BINARIZE_GRIPPER"
echo "invert_gripper: $INVERT_GRIPPER"
echo "smooth_alpha: $SMOOTH_ALPHA"
echo "smooth_gripper: $SMOOTH_GRIPPER"
echo "clip_pos: $CLIP_POS"
echo "clip_rot: $CLIP_ROT"
echo "pos_scale: $POS_SCALE"
echo "rot_scale: $ROT_SCALE"
echo "freeze_gripper: $FREEZE_GRIPPER"
echo "Log: $LOG_FILE"
echo "Connect VNC :1 for MuJoCo and :2 for HUD"
