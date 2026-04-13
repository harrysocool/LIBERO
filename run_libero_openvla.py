import argparse
import json
import os
import subprocess
import sys
import time
import textwrap
from dataclasses import dataclass

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForVision2Seq, AutoProcessor

from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv


@dataclass
class OpenVLACfg:
    model_name: str
    unnorm_key: str
    instruction: str
    prompt_template: str


class OpenVLAAgent:
    def __init__(self, cfg: OpenVLACfg):
        self.cfg = cfg
        self.local_files_only = not str(cfg.model_name).startswith(("openvla/", "http://", "https://"))

        if not torch.cuda.is_available():
            raise RuntimeError("OpenVLA requires a torch GPU/ROCm device, but none is available.")

        self.processor = AutoProcessor.from_pretrained(
            cfg.model_name,
            trust_remote_code=True,
            local_files_only=self.local_files_only,
        )
        self.model = AutoModelForVision2Seq.from_pretrained(
            cfg.model_name,
            torch_dtype=torch.bfloat16,
            device_map={"": 0},
            low_cpu_mem_usage=True,
            trust_remote_code=True,
            local_files_only=self.local_files_only,
        )

    def _format_prompt(self) -> str:
        return self.cfg.prompt_template.format(instruction=self.cfg.instruction)

    def _prepare_inputs(self, image: Image.Image):
        prompt = self._format_prompt()
        inputs = self.processor(prompt, image)

        vision_mod = self.model.vision_backbone
        vision_param = next(vision_mod.parameters())
        img_dtype = vision_param.dtype
        img_device = vision_param.device

        for key, value in list(inputs.items()):
            if isinstance(value, torch.Tensor):
                if key == "pixel_values":
                    inputs[key] = value.to(device=img_device, dtype=img_dtype)
                else:
                    inputs[key] = value.to(device=img_device)
        return prompt, inputs

    def act_with_info(self, image: Image.Image):
        prompt, inputs = self._prepare_inputs(image)
        action_dim = self.model.get_action_dim(self.cfg.unnorm_key)

        with torch.inference_mode():
            input_ids = inputs["input_ids"]
            if not torch.all(input_ids[:, -1] == 29871):
                input_ids = torch.cat(
                    (input_ids, torch.tensor([[29871]], device=input_ids.device, dtype=torch.long)),
                    dim=1,
                )

            generated_ids = self.model.generate(
                input_ids,
                attention_mask=inputs.get("attention_mask"),
                pixel_values=inputs.get("pixel_values"),
                max_new_tokens=action_dim,
                do_sample=False,
            )

        predicted_action_token_ids = generated_ids[0, -action_dim:].detach().cpu().numpy()
        discretized_actions = self.model.vocab_size - predicted_action_token_ids
        discretized_actions = np.clip(
            discretized_actions - 1,
            a_min=0,
            a_max=self.model.bin_centers.shape[0] - 1,
        )
        normalized_actions = self.model.bin_centers[discretized_actions]

        action_norm_stats = self.model.get_action_stats(self.cfg.unnorm_key)
        mask = action_norm_stats.get("mask", np.ones_like(action_norm_stats["q01"], dtype=bool))
        action_high = np.array(action_norm_stats["q99"])
        action_low = np.array(action_norm_stats["q01"])
        action = np.where(
            mask,
            0.5 * (normalized_actions + 1) * (action_high - action_low) + action_low,
            normalized_actions,
        ).astype(np.float32)

        info = {
            "prompt": prompt,
            "action_dim": int(action_dim),
            "output_token_ids": predicted_action_token_ids.tolist(),
            "normalized_action": normalized_actions.tolist(),
            "unnormalized_action": action.tolist(),
        }
        return action, info


def apply_action_postprocess(raw_action: np.ndarray, prev_action: np.ndarray | None, args) -> np.ndarray:
    action = np.asarray(raw_action, dtype=np.float32).copy()

    action[:3] *= float(args.pos_scale)
    action[3:6] *= float(args.rot_scale)

    if args.clip_pos is not None:
        action[:3] = np.clip(action[:3], -args.clip_pos, args.clip_pos)
    if args.clip_rot is not None:
        action[3:6] = np.clip(action[3:6], -args.clip_rot, args.clip_rot)

    if args.freeze_gripper:
        if prev_action is not None:
            action[6] = prev_action[6]

    if args.smooth_alpha > 0.0 and prev_action is not None:
        alpha = float(args.smooth_alpha)
        smoothed = action.copy()
        smoothed[:6] = alpha * prev_action[:6] + (1.0 - alpha) * action[:6]
        if args.smooth_gripper:
            smoothed[6] = alpha * prev_action[6] + (1.0 - alpha) * action[6]
        action = smoothed

    return action.astype(np.float32)


def preprocess_policy_image(frame: np.ndarray, args) -> np.ndarray:
    image = np.asarray(frame, dtype=np.uint8)
    if args.rotate_180:
        image = image[::-1, ::-1]

    if args.center_crop:
        crop_scale = float(args.crop_scale)
        crop_ratio = max(0.01, min(1.0, crop_scale)) ** 0.5
        h, w = image.shape[:2]
        crop_h = max(1, int(round(h * crop_ratio)))
        crop_w = max(1, int(round(w * crop_ratio)))
        y0 = max(0, (h - crop_h) // 2)
        x0 = max(0, (w - crop_w) // 2)
        image = image[y0 : y0 + crop_h, x0 : x0 + crop_w]
        image = cv2.resize(image, (w, h), interpolation=cv2.INTER_LANCZOS4)

    return image.copy()


def transform_gripper_for_env(action: np.ndarray, args) -> np.ndarray:
    action = np.asarray(action, dtype=np.float32).copy()
    if args.normalize_gripper_to_env:
        action[6] = 2.0 * action[6] - 1.0
        if args.binarize_gripper:
            action[6] = np.sign(action[6])
    if args.invert_gripper:
        action[6] = -1.0 * action[6]
    return action.astype(np.float32)


def parse_args():
    ap = argparse.ArgumentParser(description="Minimal OpenVLA rollout on a LIBERO task")
    ap.add_argument("--model", default="/home/amd/project/models/openvla-7b")
    ap.add_argument("--unnorm_key", default="bridge_orig")
    ap.add_argument("--task_suite", default="libero_spatial")
    ap.add_argument("--task_id", type=int, default=0)
    ap.add_argument("--task_order_index", type=int, default=0)
    ap.add_argument("--init_state_id", type=int, default=0)
    ap.add_argument("--instruction", default=None)
    ap.add_argument("--prompt_template", default="In:What action should the robot take to {instruction}?\nOut:")
    ap.add_argument("--camera_key", default="agentview_image")
    ap.add_argument("--action_mode", choices=["normalized", "unnorm"], default="normalized")
    ap.add_argument("--rotate_180", action="store_true")
    ap.add_argument("--center_crop", action="store_true")
    ap.add_argument("--crop_scale", type=float, default=0.9)
    ap.add_argument("--normalize_gripper_to_env", action="store_true")
    ap.add_argument("--binarize_gripper", action="store_true")
    ap.add_argument("--invert_gripper", action="store_true")
    ap.add_argument("--resolution", type=int, default=224)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_steps", type=int, default=80)
    ap.add_argument("--warmup_steps", type=int, default=5)
    ap.add_argument("--mujoco_gl", default="egl")
    ap.add_argument("--display", default=None)
    ap.add_argument("--mujoco_display", default=None)
    ap.add_argument("--hud_display", default=None)
    ap.add_argument("--show_mujoco_window", action="store_true")
    ap.add_argument("--show_hud", action="store_true")
    ap.add_argument("--split_hud_display", action="store_true")
    ap.add_argument("--mujoco_camera_name", default="frontview")
    ap.add_argument("--wait_key_ms", type=int, default=1)
    ap.add_argument("--sleep_per_step", type=float, default=0.0)
    ap.add_argument("--smooth_alpha", type=float, default=0.0)
    ap.add_argument("--smooth_gripper", action="store_true")
    ap.add_argument("--clip_pos", type=float, default=None)
    ap.add_argument("--clip_rot", type=float, default=None)
    ap.add_argument("--pos_scale", type=float, default=1.0)
    ap.add_argument("--rot_scale", type=float, default=1.0)
    ap.add_argument("--freeze_gripper", action="store_true")
    ap.add_argument("--save_dir", default=None)
    return ap.parse_args()


def save_rollout_artifacts(save_dir: str, frames: list[np.ndarray], summary: dict):
    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    if frames:
        Image.fromarray(frames[0]).save(os.path.join(save_dir, "frame_first.png"))
        Image.fromarray(frames[-1]).save(os.path.join(save_dir, "frame_last.png"))


def rgb_to_bgr_for_cv(image: np.ndarray) -> np.ndarray:
    return image[::-1, :, ::-1].copy()


def write_image_atomic(path: str, image: np.ndarray):
    tmp_path = path + ".tmp.png"
    cv2.imwrite(tmp_path, image)
    os.replace(tmp_path, path)


def draw_text_block(image: np.ndarray, lines: list[str], *, origin=(16, 28), line_height=24):
    x0, y0 = origin
    for idx, line in enumerate(lines):
        y = y0 + idx * line_height
        cv2.putText(image, line, (x0, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(image, line, (x0, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
    return image


def build_hud_frame(obs_image: np.ndarray, lines: list[str]) -> np.ndarray:
    image_bgr = rgb_to_bgr_for_cv(obs_image)
    scale = 2
    image_bgr = cv2.resize(
        image_bgr,
        (image_bgr.shape[1] * scale, image_bgr.shape[0] * scale),
        interpolation=cv2.INTER_NEAREST,
    )

    instruction_value = ""
    other_lines: list[str] = []
    for line in lines:
        if line.startswith("instruction: "):
            instruction_value = line.split(": ", 1)[1]
        else:
            other_lines.append(line)

    wrapped_instruction = textwrap.wrap(instruction_value, width=38) or [instruction_value]

    wrapped_other_lines: list[str] = []
    for line in other_lines:
        if ": " in line:
            prefix, value = line.split(": ", 1)
            chunks = textwrap.wrap(value, width=34) or [""]
            wrapped_other_lines.append(f"{prefix}: {chunks[0]}")
            wrapped_other_lines.extend([f"    {chunk}" for chunk in chunks[1:]])
        else:
            wrapped_other_lines.extend(textwrap.wrap(line, width=42) or [line])

    panel_width = 900
    line_height = 34
    title_h = 52
    section_gap = 22
    instruction_h = 36 + len(wrapped_instruction) * line_height
    stats_h = 36 + len(wrapped_other_lines) * line_height
    panel_height = max(
        image_bgr.shape[0],
        20 + title_h + section_gap + instruction_h + section_gap + stats_h + 24,
    )

    canvas = np.zeros((panel_height, image_bgr.shape[1] + panel_width, 3), dtype=np.uint8)
    canvas[:, :] = (18, 18, 18)
    canvas[: image_bgr.shape[0], : image_bgr.shape[1]] = image_bgr

    panel_x0 = image_bgr.shape[1]
    panel_x1 = panel_x0 + panel_width
    cv2.rectangle(canvas, (panel_x0, 0), (panel_x1 - 1, panel_height - 1), (34, 34, 34), thickness=-1)
    cv2.line(canvas, (panel_x0, 0), (panel_x0, panel_height - 1), (92, 92, 92), thickness=2)

    cv2.rectangle(canvas, (panel_x0 + 16, 16), (panel_x1 - 16, 16 + title_h), (52, 52, 52), thickness=-1)
    cv2.putText(canvas, "OpenVLA HUD", (panel_x0 + 34, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255, 255, 255), 2, cv2.LINE_AA)

    info_x = panel_x0 + 24
    y = 16 + title_h + 26
    cv2.putText(canvas, "Instruction", (info_x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (120, 220, 255), 2, cv2.LINE_AA)
    y += 30
    instruction_lines = [f"{wrapped_instruction[0]}"] + [f"{chunk}" for chunk in wrapped_instruction[1:]]
    draw_text_block(canvas, instruction_lines, origin=(info_x, y), line_height=line_height)

    y += len(instruction_lines) * line_height + section_gap
    cv2.putText(canvas, "Status / Action", (info_x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (120, 220, 255), 2, cv2.LINE_AA)
    y += 30
    draw_text_block(canvas, wrapped_other_lines, origin=(info_x, y), line_height=line_height)
    return canvas


def show_visual_windows(
    env,
    obs,
    action,
    *,
    instruction: str,
    camera_key: str,
    mujoco_camera_name: str,
    infer_ms: float,
    step_idx: int,
    success: bool,
    reward: float,
    wait_key_ms: int,
    show_mujoco_window: bool,
    show_hud: bool,
) -> int:
    if show_mujoco_window:
        mujoco_rgb = env.env.sim.render(camera_name=mujoco_camera_name, height=720, width=960)
        cv2.namedWindow("MuJoCo View", cv2.WINDOW_NORMAL)
        cv2.imshow("MuJoCo View", rgb_to_bgr_for_cv(mujoco_rgb))

    if show_hud:
        lines = [
            f"instruction: {instruction}",
            f"step: {step_idx}",
            f"infer_ms: {infer_ms:.0f}",
            f"reward: {reward:.3f}",
            f"success: {success}",
            f"action_xyz: {np.array2string(action[:3], precision=3, suppress_small=True)}",
            f"action_rpy: {np.array2string(action[3:6], precision=3, suppress_small=True)}",
            f"gripper: {action[6]:.3f}",
            "keys: q or ESC to quit",
        ]
        hud_bgr = build_hud_frame(obs[camera_key], lines)
        cv2.namedWindow("OpenVLA HUD", cv2.WINDOW_NORMAL)
        cv2.imshow("OpenVLA HUD", hud_bgr)

    if show_mujoco_window or show_hud:
        return cv2.waitKey(wait_key_ms) & 0xFF
    return -1


def cleanup_visual_windows(show_mujoco_window: bool, show_hud: bool):
    if show_mujoco_window:
        cv2.destroyWindow("MuJoCo View")
    if show_hud:
        cv2.destroyWindow("OpenVLA HUD")


def launch_hud_viewer(state_dir: str, display: str | None):
    env = os.environ.copy()
    if display:
        env["DISPLAY"] = display
    return subprocess.Popen(
        [
            sys.executable,
            os.path.join(os.path.dirname(__file__), "libero_hud_viewer.py"),
            "--state_dir",
            state_dir,
            "--window_name",
            "OpenVLA HUD",
        ],
        env=env,
    )


def main():
    args = parse_args()

    mujoco_display = args.mujoco_display or args.display
    if mujoco_display:
        os.environ["DISPLAY"] = mujoco_display

    os.environ.setdefault("MUJOCO_GL", args.mujoco_gl)

    hud_state_dir = None
    hud_viewer_proc = None
    if args.show_hud and args.split_hud_display:
        hud_display = args.hud_display
        if not hud_display:
            raise ValueError("--split_hud_display requires --hud_display")
        hud_state_dir = os.path.join(os.path.dirname(__file__), ".hud_state")
        os.makedirs(hud_state_dir, exist_ok=True)
        stop_path = os.path.join(hud_state_dir, "STOP")
        if os.path.exists(stop_path):
            os.remove(stop_path)
        hud_viewer_proc = launch_hud_viewer(hud_state_dir, hud_display)

    benchmark_dict = benchmark.get_benchmark_dict()
    if args.task_suite not in benchmark_dict:
        raise ValueError(f"Unknown task suite: {args.task_suite}. Choices: {sorted(benchmark_dict.keys())}")

    task_suite = benchmark_dict[args.task_suite](args.task_order_index)
    task = task_suite.get_task(args.task_id)
    instruction = args.instruction or task.language

    bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    init_states = task_suite.get_task_init_states(args.task_id)

    cfg = OpenVLACfg(
        model_name=args.model,
        unnorm_key=args.unnorm_key,
        instruction=instruction,
        prompt_template=args.prompt_template,
    )
    agent = OpenVLAAgent(cfg)

    env = OffScreenRenderEnv(
        bddl_file_name=bddl_file,
        camera_heights=args.resolution,
        camera_widths=args.resolution,
    )
    env.seed(args.seed)
    env.reset()

    init_state = init_states[args.init_state_id % len(init_states)]
    obs = env.set_init_state(init_state)

    for _ in range(args.warmup_steps):
        obs, _, _, _ = env.step(np.zeros(7, dtype=np.float32))

    low, high = env.env.action_spec
    frames = []
    actions = []
    raw_actions = []
    total_infer_ms = 0.0
    success = False
    prev_action = None

    print(f"task_suite={args.task_suite}")
    print(f"task_id={args.task_id}")
    print(f"task_name={task.name}")
    print(f"instruction={instruction}")
    print(f"model={args.model}")
    print(f"unnorm_key={args.unnorm_key}")
    print(f"camera_key={args.camera_key}")
    print(f"action_mode={args.action_mode}")
    print(f"rotate_180={args.rotate_180}")
    print(f"center_crop={args.center_crop}")
    print(f"crop_scale={args.crop_scale}")
    print(f"normalize_gripper_to_env={args.normalize_gripper_to_env}")
    print(f"binarize_gripper={args.binarize_gripper}")
    print(f"invert_gripper={args.invert_gripper}")
    print(f"init_state_id={args.init_state_id}")
    print(f"smooth_alpha={args.smooth_alpha}")
    print(f"smooth_gripper={args.smooth_gripper}")
    print(f"clip_pos={args.clip_pos}")
    print(f"clip_rot={args.clip_rot}")
    print(f"pos_scale={args.pos_scale}")
    print(f"rot_scale={args.rot_scale}")
    print(f"freeze_gripper={args.freeze_gripper}")

    try:
        for step_idx in range(args.max_steps):
            frame = preprocess_policy_image(obs[args.camera_key], args)
            if args.save_dir is not None:
                frames.append(frame.copy())

            pil_image = Image.fromarray(frame)
            t0 = time.perf_counter()
            raw_action_unnorm, info = agent.act_with_info(pil_image)
            infer_ms = (time.perf_counter() - t0) * 1000.0
            total_infer_ms += infer_ms

            if args.action_mode == "normalized":
                raw_action = np.asarray(info["normalized_action"], dtype=np.float32)
            else:
                raw_action = np.asarray(raw_action_unnorm, dtype=np.float32)

            action = apply_action_postprocess(raw_action, prev_action, args)
            action = transform_gripper_for_env(action, args)
            action = np.clip(action, low, high)
            obs, reward, done, env_info = env.step(action)
            success = bool(env.check_success())
            raw_actions.append(raw_action.tolist())
            actions.append(action.tolist())
            prev_action = action.copy()

            print(
                f"step={step_idx:03d} infer_ms={infer_ms:7.1f} reward={float(reward):.3f} "
                f"done={bool(done)} success={success} raw={np.array2string(raw_action, precision=3, suppress_small=True)} "
                f"post={np.array2string(action, precision=3, suppress_small=True)}"
            )

            if step_idx == 0:
                print(f"prompt={info['prompt']}")

            key = show_visual_windows(
                env,
                obs,
                action,
                instruction=instruction,
                camera_key=args.camera_key,
                mujoco_camera_name=args.mujoco_camera_name,
                infer_ms=infer_ms,
                step_idx=step_idx,
                success=success,
                reward=float(reward),
                wait_key_ms=args.wait_key_ms,
                show_mujoco_window=args.show_mujoco_window,
                show_hud=args.show_hud and not args.split_hud_display,
            )

            if args.show_hud and args.split_hud_display:
                lines = [
                    f"instruction: {instruction}",
                    f"step: {step_idx}",
                    f"infer_ms: {infer_ms:.0f}",
                    f"reward: {float(reward):.3f}",
                    f"success: {success}",
                    f"action_xyz: {np.array2string(action[:3], precision=3, suppress_small=True)}",
                    f"action_rpy: {np.array2string(action[3:6], precision=3, suppress_small=True)}",
                    f"gripper: {action[6]:.3f}",
                    "keys: q or ESC in HUD window to quit that viewer",
                ]
                hud_bgr = build_hud_frame(obs[args.camera_key], lines)
                write_image_atomic(os.path.join(hud_state_dir, "hud_latest.png"), hud_bgr)

            if key in (27, ord("q")):
                print("visualization requested exit")
                break

            if success or done:
                break

            if args.sleep_per_step > 0:
                time.sleep(args.sleep_per_step)
    finally:
        cleanup_visual_windows(args.show_mujoco_window, args.show_hud and not args.split_hud_display)
        if hud_state_dir is not None:
            open(os.path.join(hud_state_dir, "STOP"), "a").close()
        if hud_viewer_proc is not None:
            try:
                hud_viewer_proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                hud_viewer_proc.terminate()
        env.close()

    summary = {
        "task_suite": args.task_suite,
        "task_id": args.task_id,
        "task_name": task.name,
        "instruction": instruction,
        "model": args.model,
        "unnorm_key": args.unnorm_key,
        "camera_key": args.camera_key,
        "action_mode": args.action_mode,
        "rotate_180": bool(args.rotate_180),
        "center_crop": bool(args.center_crop),
        "crop_scale": float(args.crop_scale),
        "normalize_gripper_to_env": bool(args.normalize_gripper_to_env),
        "binarize_gripper": bool(args.binarize_gripper),
        "invert_gripper": bool(args.invert_gripper),
        "init_state_id": int(args.init_state_id),
        "smooth_alpha": float(args.smooth_alpha),
        "smooth_gripper": bool(args.smooth_gripper),
        "clip_pos": args.clip_pos,
        "clip_rot": args.clip_rot,
        "pos_scale": float(args.pos_scale),
        "rot_scale": float(args.rot_scale),
        "freeze_gripper": bool(args.freeze_gripper),
        "steps_run": len(actions),
        "success": success,
        "avg_infer_ms": None if not actions else total_infer_ms / len(actions),
        "raw_actions": raw_actions,
        "actions": actions,
    }
    print(json.dumps(summary, indent=2))

    if args.save_dir is not None:
        save_rollout_artifacts(args.save_dir, frames, summary)


if __name__ == "__main__":
    main()
