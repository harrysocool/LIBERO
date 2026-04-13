#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="$ROOT_DIR/.venv/bin/python"
PID_FILE="$ROOT_DIR/.run_libero_vnc.pid"
LOG_DIR="$ROOT_DIR/logs"
LOG_FILE="$LOG_DIR/libero_vnc.log"

MODEL_PATH="${MODEL_PATH:-/home/amd/project/models/openvla-7b-finetuned-libero-spatial}"
TASK_SUITE="${TASK_SUITE:-libero_spatial}"
TASK_ID="${TASK_ID:-0}"
INIT_STATE_ID="${INIT_STATE_ID:-0}"
CAMERA_KEY="${CAMERA_KEY:-agentview_image}"
UNNORM_KEY="${UNNORM_KEY:-libero_spatial}"
ACTION_MODE="${ACTION_MODE:-unnorm}"
ROTATE_180="${ROTATE_180:-1}"
CENTER_CROP="${CENTER_CROP:-1}"
CROP_SCALE="${CROP_SCALE:-0.9}"
NORMALIZE_GRIPPER_TO_ENV="${NORMALIZE_GRIPPER_TO_ENV:-1}"
BINARIZE_GRIPPER="${BINARIZE_GRIPPER:-1}"
INVERT_GRIPPER="${INVERT_GRIPPER:-1}"
RESOLUTION="${RESOLUTION:-224}"
MAX_STEPS="${MAX_STEPS:-100}"
WARMUP_STEPS="${WARMUP_STEPS:-10}"
SMOOTH_ALPHA="${SMOOTH_ALPHA:-0.0}"
SMOOTH_GRIPPER="${SMOOTH_GRIPPER:-0}"
CLIP_POS="${CLIP_POS:-}"
CLIP_ROT="${CLIP_ROT:-}"
POS_SCALE="${POS_SCALE:-1.0}"
ROT_SCALE="${ROT_SCALE:-1.0}"
FREEZE_GRIPPER="${FREEZE_GRIPPER:-0}"
MUJOCO_DISPLAY="${MUJOCO_DISPLAY:-:1}"
HUD_DISPLAY="${HUD_DISPLAY:-:2}"
MUJOCO_CAMERA_NAME="${MUJOCO_CAMERA_NAME:-frontview}"
WAIT_KEY_MS="${WAIT_KEY_MS:-1}"
SLEEP_PER_STEP="${SLEEP_PER_STEP:-0.0}"
MUJOCO_GL="${MUJOCO_GL:-egl}"

mkdir -p "$LOG_DIR"

if [[ -f "$PID_FILE" ]]; then
    OLD_PID="$(cat "$PID_FILE")"
    if kill -0 "$OLD_PID" 2>/dev/null; then
        echo "Already running with PID $OLD_PID"
        exit 1
    fi
    rm -f "$PID_FILE"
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
