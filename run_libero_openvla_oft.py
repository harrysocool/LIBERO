#!/usr/bin/env python3
import os
import sys
import json
import time
import argparse
import textwrap
from typing import Optional

import numpy as np
from PIL import Image
import cv2
import torch
from transformers import AutoModelForVision2Seq, AutoProcessor
try:
    # Use eval pipeline image prep to match benchmark distribution
    from openvla_oft.experiments.robot.openvla_utils import prepare_images_for_vla as oft_prepare_images_for_vla  # type: ignore
except Exception:
    oft_prepare_images_for_vla = None  # type: ignore
try:
    from prismatic.vla.constants import NUM_ACTIONS_CHUNK as PRISM_NUM_ACTIONS_CHUNK  # type: ignore
except Exception:
    PRISM_NUM_ACTIONS_CHUNK = None

# Import OFT model components (no training deps) with local fallback
try:
    from prismatic.models.projectors import ProprioProjector  # type: ignore
except Exception:
    # Fallback: local copy
    class ProprioProjector(torch.nn.Module):  # type: ignore
        def __init__(self, llm_dim: int, proprio_dim: int) -> None:
            super().__init__()
            self.llm_dim = llm_dim
            self.proprio_dim = proprio_dim
            self.fc1 = torch.nn.Linear(proprio_dim, llm_dim, bias=True)
            self.fc2 = torch.nn.Linear(llm_dim, llm_dim, bias=True)
            self.act_fn1 = torch.nn.GELU()
        def forward(self, proprio: torch.Tensor = None) -> torch.Tensor:
            x = self.fc1(proprio)
            x = self.act_fn1(x)
            x = self.fc2(x)
            return x
try:
    from prismatic.models.action_heads import L1RegressionActionHead  # type: ignore
except Exception:
    class _MLPResNetBlock(torch.nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.ffn = torch.nn.Sequential(torch.nn.LayerNorm(dim), torch.nn.Linear(dim, dim), torch.nn.ReLU())
        def forward(self, x):
            return self.ffn(x) + x
    class _MLPResNet(torch.nn.Module):
        def __init__(self, num_blocks, input_dim, hidden_dim, output_dim):
            super().__init__()
            self.layer_norm1 = torch.nn.LayerNorm(input_dim)
            self.fc1 = torch.nn.Linear(input_dim, hidden_dim)
            self.relu = torch.nn.ReLU()
            self.blocks = torch.nn.ModuleList([_MLPResNetBlock(hidden_dim) for _ in range(num_blocks)])
            self.layer_norm2 = torch.nn.LayerNorm(hidden_dim)
            self.fc2 = torch.nn.Linear(hidden_dim, output_dim)
        def forward(self, x):
            x = self.layer_norm1(x)
            x = self.fc1(x)
            x = self.relu(x)
            for b in self.blocks:
                x = b(x)
            x = self.layer_norm2(x)
            x = self.fc2(x)
            return x
    class L1RegressionActionHead(torch.nn.Module):  # type: ignore
        def __init__(self, input_dim=4096, hidden_dim=4096, action_dim=7):
            super().__init__()
            # Using ACTION_DIM=7, NUM_ACTIONS_CHUNK from runtime shim defaults
            self.model = _MLPResNet(num_blocks=2, input_dim=input_dim*7, hidden_dim=hidden_dim, output_dim=action_dim)
        def predict_action(self, actions_hidden_states):
            # actions_hidden_states: (bsz, chunk_len * action_dim, hidden_dim)
            bsz, tokens, h = actions_hidden_states.shape
            action_dim = self.model.fc2.out_features  # expected 7
            assert tokens % action_dim == 0, f"tokens ({tokens}) not divisible by action_dim ({action_dim})"
            chunk_len = tokens // action_dim
            x = actions_hidden_states.reshape(bsz, chunk_len, action_dim * h)
            return self.model(x)


def rgb_to_bgr_for_cv(image: np.ndarray) -> np.ndarray:
    # Only convert RGB->BGR for OpenCV display; do not flip vertically
    return image[:, :, ::-1].copy()


def rotate_180_np(image: np.ndarray) -> np.ndarray:
    return image[::-1, ::-1].copy()


def quat2axisangle(quat: np.ndarray) -> np.ndarray:
    """Convert quaternion (x,y,z,w) to axis-angle, matching benchmark preprocessing."""
    q = np.asarray(quat, dtype=np.float32).reshape(-1).copy()
    if q.shape[0] < 4:
        return np.zeros(3, dtype=np.float32)
    if q[3] > 1.0:
        q[3] = 1.0
    elif q[3] < -1.0:
        q[3] = -1.0
    den = float(np.sqrt(max(0.0, 1.0 - q[3] * q[3])))
    if abs(den) < 1e-8:
        return np.zeros(3, dtype=np.float32)
    return (q[:3] * (2.0 * np.arccos(q[3])) / den).astype(np.float32)


def draw_text_block(image: np.ndarray, lines: list[str], *, origin=(16, 28), line_height=24):
    x0, y0 = origin
    for idx, line in enumerate(lines):
        y = y0 + idx * line_height
        cv2.putText(image, line, (x0, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(image, line, (x0, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
    return image


def build_hud_frame(primary_rgb: np.ndarray, lines: list[str], wrist_rgb: np.ndarray | None = None) -> np.ndarray:
    # Compose a HUD canvas that shows primary image and optional wrist image stacked vertically
    prim = rgb_to_bgr_for_cv(primary_rgb)
    # Slightly larger display scale for HUD readability
    scale_factor = 1.25
    prim = cv2.resize(prim, dsize=(0, 0), fx=scale_factor, fy=scale_factor, interpolation=cv2.INTER_NEAREST)
    if wrist_rgb is not None:
        wrist = rgb_to_bgr_for_cv(wrist_rgb)
        wrist = cv2.resize(wrist, dsize=(0, 0), fx=scale_factor, fy=scale_factor, interpolation=cv2.INTER_NEAREST)
        h = prim.shape[0] + wrist.shape[0]
        w = max(prim.shape[1], wrist.shape[1])
        canvas = np.zeros((h, w, 3), dtype=np.uint8)
        canvas[:prim.shape[0], :prim.shape[1]] = prim
        canvas[prim.shape[0]:prim.shape[0]+wrist.shape[0], :wrist.shape[1]] = wrist
        image_bgr = canvas
    else:
        image_bgr = prim

    instruction_value = ""
    other_lines: list[str] = []
    for line in lines:
        if line.startswith("instruction: "):
            instruction_value = line.split(": ", 1)[1]
        else:
            other_lines.append(line)

    # Text wrapping width based on panel width (set below). Use a rough 10 px/char estimate.
    # Make the text panel twice the image width for more space.
    panel_width = image_bgr.shape[1] * 2
    avail_text_px = max(100, panel_width - 64)
    wrap_chars = max(20, avail_text_px // 10)

    wrapped_instruction = textwrap.wrap(instruction_value, width=wrap_chars) or [instruction_value]
    wrapped_other_lines = []
    for line in other_lines:
        if ": " in line:
            prefix, value = line.split(": ", 1)
            chunks = textwrap.wrap(value, width=max(16, wrap_chars - 4)) or [""]
            wrapped_other_lines.append(f"{prefix}: {chunks[0]}")
            wrapped_other_lines.extend([f"    {chunk}" for chunk in chunks[1:]])
        else:
            wrapped_other_lines.extend(textwrap.wrap(line, width=wrap_chars) or [line])

    line_height = 26
    title_h = 52
    section_gap = 22
    instruction_h = 36 + len(wrapped_instruction) * line_height
    stats_h = 36 + len(wrapped_other_lines) * line_height
    panel_height = max(
        image_bgr.shape[0], 20 + title_h + section_gap + instruction_h + section_gap + stats_h + 24
    )

    # Total canvas width = image width (left) + panel width (right, 2x image width)
    canvas = np.zeros((panel_height, image_bgr.shape[1] + panel_width, 3), dtype=np.uint8)
    canvas[:, :] = (18, 18, 18)
    canvas[: image_bgr.shape[0], : image_bgr.shape[1]] = image_bgr

    panel_x0 = image_bgr.shape[1]
    panel_x1 = panel_x0 + panel_width
    cv2.rectangle(canvas, (panel_x0, 0), (panel_x1 - 1, panel_height - 1), (34, 34, 34), thickness=-1)
    cv2.line(canvas, (panel_x0, 0), (panel_x0, panel_height - 1), (92, 92, 92), thickness=2)

    cv2.rectangle(canvas, (panel_x0 + 16, 16), (panel_x1 - 16, 16 + title_h), (52, 52, 52), thickness=-1)
    cv2.putText(canvas, "OpenVLA-OFT HUD", (panel_x0 + 34, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255, 255, 255), 2, cv2.LINE_AA)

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


class OFTAgent:
    def __init__(self, model_path: str, unnorm_key: str, resolution: int = 224) -> None:
        self.model_path = model_path
        self.unnorm_key = unnorm_key
        self.resolution = resolution
        # Cache heavy components across steps
        self._action_head = None
        self._proprio_projector = None

        self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModelForVision2Seq.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )
        self.model.eval().to("cuda" if torch.cuda.is_available() else "cpu")
        try:
            self.model.generation_config.use_cache = True
        except Exception:
            pass

        # Cache prompt tokens for reuse
        self.cached_prompt = None
        self.cached_input_ids = None
        self.cached_attention_mask = None

        # Decide unnorm_key based on stats if available on the loaded model, else fall back to local JSON
        # Always attempt to load and inject local dataset_statistics.json (community-recommended)
        # This overrides any embedded stats in the HF checkpoint for more accurate un-normalization on LIBERO.
        stats_path = os.path.join(model_path, "dataset_statistics.json")
        injected = False
        if os.path.isfile(stats_path):
            try:
                with open(stats_path, "r") as f:
                    local_stats = json.load(f)
                if isinstance(local_stats, dict) and local_stats:
                    self.model.norm_stats = local_stats
                    injected = True
                    keys = list(local_stats.keys())
                    if "libero_spatial_no_noops" in keys:
                        self.unnorm_key = "libero_spatial_no_noops"
                        print("[oft] injected dataset_statistics.json and set unnorm_key='libero_spatial_no_noops'")
                    elif self.unnorm_key not in keys:
                        # Fall back to a present key to avoid assertion inside model
                        fallback = keys[0]
                        self.unnorm_key = fallback
                        print(f"[oft] injected dataset_statistics.json and set unnorm_key='{fallback}' (fallback)")
            except Exception as e:
                print(f"[oft] failed to inject dataset_statistics.json: {e}")

        # If no local stats injected, try to choose from embedded stats
        if not injected:
            try:
                stats = getattr(self.model, "norm_stats", None)
                if isinstance(stats, dict) and stats:
                    model_norm_keys = list(stats.keys())
                    if self.unnorm_key not in model_norm_keys:
                        for cand in ("libero_spatial_no_noops", "bridge_orig"):
                            if cand in model_norm_keys:
                                print(f"[oft] switching unnorm_key to '{cand}' based on model.norm_stats")
                                self.unnorm_key = cand
                                break
            except Exception:
                pass

    def _prepare_inputs(self, image: Image.Image, instruction: str, image2: Image.Image | None = None):
        # Align prompt with eval path: include a space after 'In:' and lower-case instruction
        prompt = f"In: What action should the robot take to {instruction.lower()}?\nOut:"

        # Process primary image together with text to get consistent tokenization
        primary = self.processor(text=prompt, images=image, return_tensors="pt")
        for k, v in primary.items():
            if isinstance(v, torch.Tensor):
                primary[k] = v.to(self.model.device)

        # If wrist image is provided, process separately and concatenate along channel dim
        if image2 is not None:
            wrist = self.processor(text=prompt, images=image2, return_tensors="pt")
            for k, v in wrist.items():
                if isinstance(v, torch.Tensor):
                    wrist[k] = v.to(self.model.device)
            # Concatenate pixel values along channels: [B, C, H, W] cat [B, C, H, W] -> [B, 2C, H, W]
            primary["pixel_values"] = torch.cat([primary["pixel_values"], wrist["pixel_values"]], dim=1)
            try:
                self.model.vision_backbone.set_num_images_in_input(2)
            except Exception:
                pass
        else:
            try:
                self.model.vision_backbone.set_num_images_in_input(1)
            except Exception:
                pass

        # Cache text tokens for reuse
        if self.cached_input_ids is None:
            self.cached_prompt = prompt
            self.cached_input_ids = primary.get("input_ids")
            self.cached_attention_mask = primary.get("attention_mask")

        inputs = {
            "input_ids": self.cached_input_ids,
            "attention_mask": self.cached_attention_mask,
            "pixel_values": primary.get("pixel_values"),
        }
        return prompt, inputs

    def _find_checkpoint_file(self, pattern: str) -> str | None:
        try:
            files = [f for f in os.listdir(self.model_path) if pattern in f and "checkpoint" in f]
            if len(files) == 1:
                path = os.path.join(self.model_path, files[0])
                print(f"[oft] found {pattern} checkpoint: {path}")
                return path
        except Exception:
            pass
        return None

    def _load_action_components(self) -> tuple[object | None, object | None]:
        # Load L1RegressionActionHead and ProprioProjector from checkpoint dir if available
        if L1RegressionActionHead is None or ProprioProjector is None:
            return None, None
        # Return cached if already initialized
        if self._action_head is not None and self._proprio_projector is not None:
            return self._action_head, self._proprio_projector
        try:
            llm_dim = int(getattr(self.model, "llm_dim", 4096))
        except Exception:
            llm_dim = 4096
        # Instantiate head; if state load fails, still return initialized module
        try:
            action_head = L1RegressionActionHead(input_dim=llm_dim, hidden_dim=llm_dim, action_dim=int(self.model.get_action_dim(self.unnorm_key)))
            ah_path = self._find_checkpoint_file("action_head")
            if ah_path:
                try:
                    state = torch.load(ah_path, weights_only=True)
                    new_state = { (k[7:] if k.startswith("module.") else k): v for k, v in state.items() }
                    action_head.load_state_dict(new_state, strict=False)
                    print("[oft] action_head state loaded")
                except Exception as e:
                    print(f"[oft] action_head load failed: {e}; using init weights")
            action_head = action_head.to(torch.bfloat16).to(self.model.device)
        except Exception as e:
            print(f"[oft] action_head init failed: {e}")
            action_head = None
        # Instantiate proprio projector similarly
        try:
            proprio_dim = int(getattr(self.model, "proprio_dim", 8))
            proprio_projector = ProprioProjector(llm_dim=llm_dim, proprio_dim=proprio_dim)
            pp_path = self._find_checkpoint_file("proprio_projector")
            if pp_path:
                try:
                    state = torch.load(pp_path, weights_only=True)
                    new_state = { (k[7:] if k.startswith("module.") else k): v for k, v in state.items() }
                    proprio_projector.load_state_dict(new_state, strict=False)
                    print("[oft] proprio_projector state loaded")
                except Exception as e:
                    print(f"[oft] proprio_projector load failed: {e}; using init weights")
            proprio_projector = proprio_projector.to(torch.bfloat16).to(self.model.device)
        except Exception as e:
            print(f"[oft] proprio_projector init failed: {e}")
            proprio_projector = None
        # Cache for reuse
        self._action_head = action_head
        self._proprio_projector = proprio_projector
        return self._action_head, self._proprio_projector

    def _normalize_proprio(self, proprio: np.ndarray) -> np.ndarray:
        try:
            stats = getattr(self.model, "norm_stats", None)
            if not isinstance(stats, dict):
                return proprio
            pstats = stats[self.unnorm_key].get("proprio")
            if pstats is None:
                return proprio
            # Use q01/q99 + mask
            mask = np.array(pstats.get("mask", np.ones_like(pstats["q01"], dtype=bool)))
            hi = np.array(pstats["q99"])
            lo = np.array(pstats["q01"])
            # If dims mismatch, skip normalization to avoid broadcasting errors
            if proprio.shape[-1] != lo.shape[-1]:
                return proprio.astype(np.float32)
            norm = np.clip(np.where(mask, 2.0 * (proprio - lo) / (hi - lo + 1e-8) - 1.0, proprio), -1.0, 1.0)
            return norm.astype(np.float32)
        except Exception:
            return proprio

    def _normalize_proprio_eval(self, proprio: np.ndarray) -> np.ndarray:
        """Normalize proprio exactly like the eval path (q01/q99 with mask)."""
        try:
            stats = getattr(self.model, "norm_stats", None)
            if not isinstance(stats, dict):
                return proprio.astype(np.float32)
            pstats = stats[self.unnorm_key].get("proprio")
            if pstats is None:
                return proprio.astype(np.float32)
            lo = np.asarray(pstats.get("q01"), dtype=np.float32)
            hi = np.asarray(pstats.get("q99"), dtype=np.float32)
            mask = np.asarray(pstats.get("mask", np.ones_like(lo, dtype=bool)))
            if proprio.shape[-1] != lo.shape[-1]:
                return proprio.astype(np.float32)
            norm = np.where(mask, 2.0 * (proprio - lo) / (hi - lo + 1e-8) - 1.0, proprio)
            return np.clip(norm, -1.0, 1.0).astype(np.float32)
        except Exception:
            return proprio.astype(np.float32)

    def _get_proprio_dim_from_stats(self) -> int | None:
        try:
            stats = getattr(self.model, "norm_stats", None)
            if not isinstance(stats, dict):
                return None
            pstats = stats[self.unnorm_key].get("proprio")
            if pstats is None:
                return None
            return int(np.array(pstats["q01"]).shape[-1])
        except Exception:
            return None

    def _extract_proprio8_from_obs(self, obs: dict) -> np.ndarray:
        """Extract an 8-D proprio vector matching projector trained shape.
        Preference:
          1) robot0_eef_pos(3)+quat2axisangle(robot0_eef_quat)(3)+robot0_gripper_qpos(1)
          2) robot0_joint_pos(7)+robot0_gripper_qpos(1)
          3) zeros(8)
        """
        try:
            if "robot0_eef_pos" in obs and "robot0_eef_quat" in obs and "robot0_gripper_qpos" in obs:
                eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float32).reshape(-1)
                quat = np.asarray(obs["robot0_eef_quat"], dtype=np.float32).reshape(-1)
                grip = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32).reshape(-1)
                if eef.size >= 3 and quat.size >= 4 and grip.size >= 1:
                    aa = quat2axisangle(quat[:4])
                    vec = np.concatenate([eef[:3], aa[:3], grip], axis=0)
                    if vec.shape[0] == 8:
                        return vec
        except Exception:
            pass
        try:
            if "robot0_joint_pos" in obs and "robot0_gripper_qpos" in obs:
                j = np.asarray(obs["robot0_joint_pos"], dtype=np.float32).reshape(-1)
                grip = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32).reshape(-1)
                if j.size >= 7 and grip.size >= 1:
                    vec = np.concatenate([j[:7], grip], axis=0)
                    if vec.shape[0] == 8:
                        return vec
        except Exception:
            pass
        return np.zeros((8,), dtype=np.float32)

    def predict_chunk(self, image: Image.Image, instruction: str, k: int, image2: Image.Image | None = None, proprio: np.ndarray | None = None, force_bins: bool = False):
        k = max(1, int(k))
        t_p0 = time.perf_counter()
        prompt, inputs = self._prepare_inputs(image, instruction, image2=image2)
        prepare_ms = (time.perf_counter() - t_p0) * 1000.0

        # Prefer regression head + proprio if available; else fall back to discrete tokens
        actions_unnorm = []
        actions_norm = []
        # Define defaults used in info payload regardless of decode path
        try:
            action_dim = int(self.model.get_action_dim(self.unnorm_key))
        except Exception:
            action_dim = 7
        max_tokens = int(action_dim * k)
        bin_groups = 0
        decode_mode = "unknown"
        t_g0 = time.perf_counter()
        with torch.inference_mode(), torch.autocast(device_type=("cuda" if torch.cuda.is_available() else "cpu"), dtype=torch.bfloat16):
            ah, pp = self._load_action_components()
            if force_bins:
                # Force discrete token decoding path
                ah = None
                try:
                    print("[oft] force_bins=1: use discrete token decoding")
                except Exception:
                    pass
            if ah is not None:
                p = None
                # Determine proprio vector and dimension
                if proprio is not None:
                    p_raw = np.asarray(proprio, dtype=np.float32)
                else:
                    pd = self._get_proprio_dim_from_stats() or 8
                    p_raw = np.zeros((pd,), dtype=np.float32)
                p = self._normalize_proprio(p_raw)

                # Ensure projector matches proprio dim; (re)instantiate if needed
                pd = int(p.shape[-1])
                if pp is None or getattr(pp, 'proprio_dim', None) != pd:
                    try:
                        llm_dim = int(getattr(self.model, "llm_dim", 4096))
                    except Exception:
                        llm_dim = 4096
                    pp = ProprioProjector(llm_dim=llm_dim, proprio_dim=pd).to(torch.bfloat16).to(self.model.device)
                    pp_path = self._find_checkpoint_file("proprio_projector")
                    if pp_path:
                        try:
                            state = torch.load(pp_path, weights_only=True)
                            new_state = { (k[7:] if k.startswith("module.") else k): v for k, v in state.items() }
                            pp.load_state_dict(new_state, strict=False)
                            print("[oft] proprio_projector (reshaped) state loaded")
                        except Exception as e:
                            print(f"[oft] proprio_projector (reshaped) load failed: {e}; using init weights")
                    # Update cache
                    self._proprio_projector = pp
                act, _ = self.model.predict_action(
                    **inputs,
                    unnorm_key=self.unnorm_key,
                    do_sample=False,
                    proprio=p,
                    proprio_projector=pp,
                    action_head=ah,
                    use_film=False,
                )
                # Debug: report raw shape and model settings
                try:
                    vb = getattr(self.model, 'vision_backbone', None)
                    nimg = vb.get_num_images_in_input() if vb is not None else None
                except Exception:
                    nimg = None
                try:
                    raw_shape = tuple(act.shape) if hasattr(act, 'shape') else (len(act),)
                except Exception:
                    raw_shape = ('unknown',)
                print(f"[oft][debug] predict_action raw_shape={raw_shape} | requested_k={k} | NUM_ACTIONS_CHUNK={PRISM_NUM_ACTIONS_CHUNK} | num_images_in_input={nimg} | action_dim={action_dim}")

                # Normalize output shape to [K, action_dim]
                try:
                    if isinstance(act, torch.Tensor):
                        act_np = act.detach().cpu().numpy()
                    else:
                        act_np = np.asarray(act)
                    if act_np.ndim == 3 and act_np.shape[0] == 1:
                        # [1, K, A] -> [K, A]
                        act_np = act_np[0]
                    elif act_np.ndim == 1 and act_np.shape[0] == action_dim:
                        # [A] -> [1, A]
                        act_np = act_np[None, :]
                except Exception:
                    act_np = np.asarray(act)
                try:
                    print(f"[oft][debug] normalized_shape={tuple(act_np.shape)}")
                except Exception:
                    pass
                # Append up to k actions
                for i in range(min(int(getattr(act_np, 'shape', [0])[0]), k)):
                    actions_unnorm.append(np.asarray(act_np[i], dtype=np.float32))
                decode_mode = "regression"
            else:
                # fallback to discrete token bins (slower, less stable for OFT)
                # Ensure prompt ends with the special empty token (29871) to match training-time inputs
                input_ids = inputs["input_ids"]
                attention_mask = inputs.get("attention_mask")
                try:
                    if not torch.all(input_ids[:, -1] == 29871):
                        pad_tok = torch.tensor([[29871]], device=input_ids.device, dtype=input_ids.dtype)
                        input_ids = torch.cat((input_ids, pad_tok), dim=1)
                        if attention_mask is not None:
                            one = torch.ones((attention_mask.shape[0], 1), device=attention_mask.device, dtype=attention_mask.dtype)
                            attention_mask = torch.cat((attention_mask, one), dim=1)
                except Exception:
                    pass
                generated_ids = self.model.generate(
                    input_ids,
                    attention_mask=attention_mask,
                    pixel_values=inputs.get("pixel_values"),
                    max_new_tokens=max_tokens,
                    do_sample=False,
                    use_cache=True,
                )
                gen_arr = generated_ids[0].detach().cpu().numpy()
                tail = gen_arr[-max_tokens:]
                vocab_size = int(self.model.vocab_size)
                bin_centers = np.asarray(self.model.bin_centers)
                s = self.model.get_action_stats(self.unnorm_key)
                mask = s.get("mask", np.ones_like(s["q01"], dtype=bool))
                a_hi = np.array(s["q99"])  # shape (7,)
                a_lo = np.array(s["q01"])  # shape (7,)
                bin_count = int(bin_centers.shape[0])
                def is_bin_token(tid: int) -> bool:
                    return 1 <= (vocab_size - int(tid)) <= bin_count
                buf = []
                for tid in tail.tolist():
                    if is_bin_token(tid):
                        buf.append(int(tid))
                        if len(buf) == action_dim:
                            tok = np.array(buf, dtype=np.int64)
                            disc = vocab_size - tok
                            disc = np.clip(disc - 1, a_min=0, a_max=bin_count - 1)
                            norm = bin_centers[disc]
                            unnorm = np.where(mask, 0.5 * (norm + 1) * (a_hi - a_lo) + a_lo, norm).astype(np.float32)
                            actions_unnorm.append(unnorm)
                            bin_groups += 1
                            buf = []
                            if len(actions_unnorm) >= k:
                                break
                decode_mode = "bins"
        generate_ms = (time.perf_counter() - t_g0) * 1000.0
        post_ms = (time.perf_counter() - t_g0) * 1000.0 - generate_ms
        info = {
            "prompt": prompt,
            "prompt_token_ids": inputs["input_ids"].detach().cpu().numpy().astype(np.int64).tolist() if isinstance(inputs.get("input_ids"), torch.Tensor) else None,
            "action_dim": action_dim,
            "max_new_tokens": max_tokens,
            "generated_actions": int(len(actions_unnorm)),
            "bin_groups": int(bin_groups),
            "requested_k": int(k),
            "timings": {
                "prepare_ms": prepare_ms,
                "generate_ms": generate_ms,
                "post_ms": post_ms,
            },
            "mode": decode_mode,
            "force_bins": bool(force_bins),
            "unnorm_key": self.unnorm_key,
        }
        return actions_norm, actions_unnorm, info


def parse_args():
    ap = argparse.ArgumentParser(description="OpenVLA-OFT rollout (minimal, inference-only)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--unnorm_key", default="bridge_orig")
    ap.add_argument("--instruction", default=None)
    ap.add_argument("--task_idx", type=int, default=0, help="Index of task in LIBERO suite (default 0)")
    ap.add_argument("--init_idx", type=int, default=0, help="Index of initial state for the task (default 0)")
    ap.add_argument("--dump_proprio", action="store_true", help="Dump raw proprio components for parity debugging")
    ap.add_argument("--camera_key", default="agentview_image")
    ap.add_argument("--resolution", type=int, default=256)
    ap.add_argument("--rotate_180", action="store_true")
    ap.add_argument("--center_crop", action="store_true")
    # Kept for compatibility, but benchmark-style preprocessing uses a fixed resize + center crop path.
    ap.add_argument("--crop_scale", type=float, default=1.0)
    ap.add_argument("--max_steps", type=int, default=60)
    # Benchmark-style wait/stabilization and open-loop execution defaults
    ap.add_argument("--warmup_steps", type=int, default=10)
    ap.add_argument("--chunk_k", type=int, default=8)
    # Execute all generated actions per re-query by default to match benchmark open-loop behavior
    ap.add_argument("--exec_n", type=int, default=8)
    ap.add_argument("--use_proprio", type=int, default=1, help="Use 8-D proprio in regression path (1=yes, 0=no)")
    ap.add_argument("--use_wrist", type=int, default=1, help="Use wrist/eye-in-hand image if available (1=yes, 0=no)")
    ap.add_argument("--no_chunk", action="store_true", help="Single-step mode: use K=1 and execute 1 action per loop")
    ap.add_argument("--show_hud", action="store_true")
    ap.add_argument("--wait_key_ms", type=int, default=1)
    ap.add_argument("--save_dir", default=None)
    # Postprocess & mapping options (align to standard VLA script)
    ap.add_argument("--pos_scale", type=float, default=1.0)
    ap.add_argument("--rot_scale", type=float, default=1.0)
    ap.add_argument("--freeze_gripper", action="store_true")
    ap.add_argument("--smooth_alpha", type=float, default=0.0)
    ap.add_argument("--smooth_gripper", action="store_true")
    ap.add_argument("--normalize_gripper_to_env", action="store_true")
    ap.add_argument("--binarize_gripper", action="store_true")
    ap.add_argument("--invert_gripper", action="store_true")
    # Force discrete token decoding (disable regression head)
    ap.add_argument("--force_bins", type=int, default=0)
    # Removed auto place-phase logic (revert)
    ap.set_defaults(
        normalize_gripper_to_env=True,
        binarize_gripper=True,
        invert_gripper=True,
        smooth_gripper=False,
    )
    args = ap.parse_args()
    # Apply historical stable preset defaults when flags are omitted (match non-OFT)
    if not args.center_crop:
        args.center_crop = True
    # Allow environment to override rotation explicitly to match eval
    env_rot = os.environ.get("ROTATE_180")
    if env_rot is not None:
        args.rotate_180 = env_rot.strip() in {"1", "true", "True"}

    # Keep a concise startup summary for easier config diffing.
    print("[oft] gripper config:")
    print(f"[oft]   normalize_gripper_to_env={args.normalize_gripper_to_env}")
    print(f"[oft]   binarize_gripper={args.binarize_gripper}")
    print(f"[oft]   invert_gripper={args.invert_gripper}")
    print(f"[oft]   smooth_gripper={args.smooth_gripper}")
    print(f"[oft]   smooth_alpha={args.smooth_alpha}")
    print(f"[oft] image config: rotate_180={args.rotate_180} center_crop={args.center_crop} crop_scale={args.crop_scale} resolution={args.resolution}")
    return args


def main():
    args = parse_args()

    # Print resolved runtime configuration for easy inspection.
    print("[oft] runtime configuration:")
    for key in sorted(vars(args).keys()):
        print(f"[oft]   {key}={getattr(args, key)!r}")

    # Load dummy LIBERO frame generator to mimic env; here we only demo inference path on the observation
    # Robust import for local LIBERO layouts
    try:
        # Local pattern used by standard VLA script in this repo
        from libero.libero import benchmark, get_libero_path  # type: ignore
        from libero.libero.envs import OffScreenRenderEnv  # type: ignore
        def get_benchmark_dict():
            return benchmark.get_benchmark_dict()
        from run_libero_openvla import (
            preprocess_policy_image,
            apply_action_postprocess,
            transform_gripper_for_env,
        )  # reuse local utilities
    except Exception:
        try:
            # Alternate pattern used by OFT repo
            from libero.libero.envs import OffScreenRenderEnv  # type: ignore
            from libero.libero.benchmark import get_benchmark_dict  # type: ignore
            from libero.lifelong.utils.utils import get_libero_path  # type: ignore
            from run_libero_openvla import (
                preprocess_policy_image,
                apply_action_postprocess,
                transform_gripper_for_env,
            )  # reuse local utilities
        except Exception as e:
            print(f"OFT: Could not import LIBERO env modules: {e}")
            sys.exit(1)

    benchmark_dict = get_benchmark_dict()
    task_suite = benchmark_dict["libero_spatial"](0)
    task = task_suite.get_task(args.task_idx)
    instruction = args.instruction or task.language

    bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    env = OffScreenRenderEnv(bddl_file_name=bddl_file, camera_heights=args.resolution, camera_widths=args.resolution)
    env.seed(0)
    env.reset()
    # Select the requested initial state for the chosen task
    try:
        init_states = task_suite.get_task_init_states(args.task_idx)
        init_state = init_states[args.init_idx]
    except Exception:
        init_state = task_suite.get_task_init_states(0)[0]
    obs = env.set_init_state(init_state)

    dump_once = os.environ.get("DUMP_FIRST_STEP", "0") in {"1", "true", "True"}
    dump_dir = os.environ.get("DUMP_DIR", "/home/amd/project/openvla_projs/libero/dumps")

    # Dump the exact init-state observation before any warmup steps.
    if dump_once:
        try:
            os.makedirs(dump_dir, exist_ok=True)
            init_state_like_benchmark = np.concatenate(
                (
                    np.asarray(obs.get("robot0_eef_pos", np.zeros((3,), dtype=np.float32)), dtype=np.float32),
                    quat2axisangle(np.asarray(obs.get("robot0_eef_quat", np.zeros((4,), dtype=np.float32)), dtype=np.float32)),
                    np.asarray(obs.get("robot0_gripper_qpos", np.zeros((2,), dtype=np.float32)), dtype=np.float32),
                )
            )
            np.save(os.path.join(dump_dir, "hud_init_obs_state.npy"), np.asarray(init_state_like_benchmark, dtype=np.float32))
            np.save(os.path.join(dump_dir, "hud_init_robot0_eef_pos.npy"), np.asarray(obs.get("robot0_eef_pos", np.zeros((3,), dtype=np.float32)), dtype=np.float32))
            np.save(os.path.join(dump_dir, "hud_init_robot0_eef_quat.npy"), np.asarray(obs.get("robot0_eef_quat", np.zeros((4,), dtype=np.float32)), dtype=np.float32))
            np.save(os.path.join(dump_dir, "hud_init_robot0_gripper_qpos.npy"), np.asarray(obs.get("robot0_gripper_qpos", np.zeros((2,), dtype=np.float32)), dtype=np.float32))
        except Exception as e:
            print(f"[oft] init-state dump failed: {e}")

    for _ in range(args.warmup_steps):
        obs, _, _, _ = env.step(np.zeros(7, dtype=np.float32))

    # Mirror benchmark observation construction so proprio matches exactly.
    def _prepare_hud_observation(raw_obs: dict):
        obs_out = {}
        # Use the same keys and ordering as benchmark prepare_observation().
        obs_out["full_image"] = preprocess_policy_image(raw_obs[args.camera_key], argparse.Namespace(
            rotate_180=args.rotate_180, center_crop=args.center_crop, crop_scale=args.crop_scale
        ))
        if args.use_wrist:
            wrist_key = None
            for k in raw_obs.keys():
                if "wrist" in k or "eye_in_hand" in k:
                    wrist_key = k
                    break
            if wrist_key is not None:
                obs_out["wrist_image"] = preprocess_policy_image(raw_obs[wrist_key], argparse.Namespace(
                    rotate_180=args.rotate_180, center_crop=args.center_crop, crop_scale=args.crop_scale
                ))
        obs_out["state"] = np.concatenate(
            (
                np.asarray(raw_obs["robot0_eef_pos"], dtype=np.float32),
                quat2axisangle(np.asarray(raw_obs["robot0_eef_quat"], dtype=np.float32)),
                np.asarray(raw_obs["robot0_gripper_qpos"], dtype=np.float32),
            )
        )
        return obs_out

    agent = OFTAgent(args.model, args.unnorm_key, args.resolution)

    frames = []
    prev_action: np.ndarray | None = None
    for step_idx in range(args.max_steps):
        # Mirror benchmark observation structure exactly.
        hud_obs = _prepare_hud_observation(obs)
        frame_raw = obs[args.camera_key]
        frame_model = hud_obs["full_image"]
        wrist_key = None
        if args.use_wrist and "wrist_image" in hud_obs:
            frame_wrist_model = hud_obs["wrist_image"]
            pil_image2 = Image.fromarray(frame_wrist_model)
            wrist_key = next((k for k in obs.keys() if "wrist" in k or "eye_in_hand" in k), None)
            print(f"[oft] using wrist image key: {wrist_key}")
        else:
            frame_wrist_model = None
            pil_image2 = None
        pil_image = Image.fromarray(frame_model)
        if dump_once and step_idx == 0:
            print(f"[oft] image parity: primary_model_shape={frame_model.shape} wrist_model_shape={None if frame_wrist_model is None else frame_wrist_model.shape}")

        t0 = time.perf_counter()
        proprio = None
        proprio_norm = None
        if args.use_proprio:
            proprio = np.asarray(hud_obs["state"], dtype=np.float32)
            proprio_norm = agent._normalize_proprio_eval(proprio)
        k = 1 if args.no_chunk else args.chunk_k
        # Pass raw proprio into the model path so normalization happens exactly once,
        # matching the benchmark eval pipeline.
        actions_norm, actions_unnorm, info = agent.predict_chunk(
            pil_image,
            instruction,
            k,
            image2=pil_image2,
            proprio=proprio if args.use_proprio else None,
            force_bins=bool(args.force_bins),
        )
        try:
            print(f"[oft] decode_mode={info.get('mode')} actions={len(actions_unnorm)}")
        except Exception:
            pass
        infer_ms = (time.perf_counter() - t0) * 1000.0

        if dump_once:
            try:
                os.makedirs(dump_dir, exist_ok=True)
                Image.fromarray(frame_raw).save(os.path.join(dump_dir, "hud_primary_raw.png"))
                if wrist_key is not None and "wrist_image" in hud_obs:
                    Image.fromarray(np.asarray(hud_obs["wrist_image"], dtype=np.uint8)).save(os.path.join(dump_dir, "hud_wrist_raw.png"))
                Image.fromarray(np.asarray(hud_obs["full_image"], dtype=np.uint8)).save(os.path.join(dump_dir, "hud_primary_processed.png"))
                if frame_wrist_model is not None:
                    Image.fromarray(np.asarray(frame_wrist_model, dtype=np.uint8)).save(os.path.join(dump_dir, "hud_wrist_processed.png"))
                pil_image.save(os.path.join(dump_dir, "model_primary_pil.png"))
                if pil_image2 is not None:
                    pil_image2.save(os.path.join(dump_dir, "model_wrist_pil.png"))
                np.save(os.path.join(dump_dir, "hud_proprio_norm.npy"), np.asarray(proprio_norm, dtype=np.float32) if proprio_norm is not None else np.zeros((8,), dtype=np.float32))
                np.save(os.path.join(dump_dir, "hud_proprio_raw_unscaled.npy"), np.asarray(proprio, dtype=np.float32) if proprio is not None else np.zeros((8,), dtype=np.float32))
                if args.dump_proprio:
                    try:
                        raw_state = np.asarray(hud_obs.get("state", np.zeros((8,), dtype=np.float32)), dtype=np.float32)
                        np.save(os.path.join(dump_dir, "hud_obs_state.npy"), raw_state)
                        np.save(os.path.join(dump_dir, "hud_robot0_eef_pos.npy"), np.asarray(obs.get("robot0_eef_pos", np.zeros((3,), dtype=np.float32)), dtype=np.float32))
                        np.save(os.path.join(dump_dir, "hud_robot0_eef_quat.npy"), np.asarray(obs.get("robot0_eef_quat", np.zeros((4,), dtype=np.float32)), dtype=np.float32))
                        np.save(os.path.join(dump_dir, "hud_robot0_gripper_qpos.npy"), np.asarray(obs.get("robot0_gripper_qpos", np.zeros((2,), dtype=np.float32)), dtype=np.float32))
                    except Exception as e:
                        print(f"[oft] raw proprio dump failed: {e}")
                np.save(os.path.join(dump_dir, "hud_action0_unnorm.npy"), np.asarray(actions_unnorm[0], dtype=np.float32) if actions_unnorm else np.zeros((7,), dtype=np.float32))
                with open(os.path.join(dump_dir, "hud_info.json"), "w", encoding="utf-8") as f:
                    json.dump(info, f, indent=2)
                dump_once = False
            except Exception as e:
                print(f"[oft] first-step dump failed: {e}")

        # Execute actions (open-loop)
        # Decide how many actions to execute this loop
        n = 1 if args.no_chunk else min(len(actions_unnorm), args.exec_n)
        if n <= 0:
            n = 1
            actions_seq = [np.zeros(7, dtype=np.float32)]
        else:
            actions_seq = actions_unnorm[:n]
        env_ms_total = 0.0
        for i, raw in enumerate(actions_seq):
            action = np.asarray(raw, dtype=np.float32)
            # Apply standard postprocess and gripper mapping for consistency
            try:
                action = apply_action_postprocess(action, prev_action, args)
                action = transform_gripper_for_env(action, args)
                # Clip to environment action space bounds (align with non-OFT path)
                try:
                    low = np.asarray(env.action_space.low, dtype=np.float32)
                    high = np.asarray(env.action_space.high, dtype=np.float32)
                    action = np.clip(action, low, high)
                except Exception:
                    pass
            except Exception:
                pass
            # Debug: print action stats
            try:
                pos_mag = float(np.linalg.norm(action[:3]))
                rot_mag = float(np.linalg.norm(action[3:6]))
                print(f"[oft] exec {i+1}/{n} action pos=({action[0]:.3f},{action[1]:.3f},{action[2]:.3f}) | rot=({action[3]:.3f},{action[4]:.3f},{action[5]:.3f}) | grip={action[6]:.3f} | |pos|={pos_mag:.3f} |rot|={rot_mag:.3f}")
            except Exception:
                pass
            prev_action = action.copy()
            t_env0 = time.perf_counter()
            obs, reward, done, env_info = env.step(action)
            env_ms_total += (time.perf_counter() - t_env0) * 1000.0
            if done or bool(env.check_success()):
                break

        if args.show_hud:
            per_act_gen = (info['timings']['generate_ms'] / max(1, info['generated_actions'])) if info['generated_actions'] else info['timings']['generate_ms']
            lines = [
                f"instruction: {instruction}",
                f"step: {step_idx}",
                f"infer_ms: {infer_ms:.0f}",
                f"prep/gen/post: {info['timings']['prepare_ms']:.0f} / {info['timings']['generate_ms']:.0f} / {info['timings']['post_ms']:.0f}",
                f"gen_ms_per_action: {per_act_gen:.1f}",
                f"env_ms_total: {env_ms_total:.0f}",
                f"chunk K/N: {info.get('requested_k')} / {n} (gen_actions {info['generated_actions']})",
                f"reward: {float(reward):.3f}",
                f"unnorm: {info.get('unnorm_key')}",
                f"act.pos: {action[0]:.2f},{action[1]:.2f},{action[2]:.2f}",
                f"act.rot: {action[3]:.2f},{action[4]:.2f},{action[5]:.2f}",
                f"act.grip: {action[6]:.2f}",
            ]
            # Try to include wrist image in HUD if available
            wrist_frame = None
            if obs is not None and isinstance(obs, dict):
                try:
                    wrist_key = None
                    for k in obs.keys():
                        if "wrist" in k or "eye_in_hand" in k:
                            wrist_key = k
                            break
                    if wrist_key is not None:
                        wrist_frame = preprocess_policy_image(obs[wrist_key], argparse.Namespace(
                            rotate_180=args.rotate_180, center_crop=args.center_crop, crop_scale=args.crop_scale
                        ))
                except Exception:
                    wrist_frame = None
            # Show the same orientation that the model consumes so the HUD matches the benchmark view.
            hud = build_hud_frame(frame_model, lines, wrist_frame)
            cv2.imshow("OpenVLA-OFT HUD", hud)
            key = cv2.waitKey(args.wait_key_ms) & 0xFF
            if key in (27, ord("q")):
                break

        if args.save_dir:
            frames.append(frame_model.copy())

        if done or bool(env.check_success()):
            break

    if args.show_hud:
        try:
            cv2.destroyWindow("OpenVLA-OFT HUD")
        except Exception:
            pass

    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)
        with open(os.path.join(args.save_dir, "summary.json"), "w") as f:
            json.dump({"steps": step_idx + 1}, f, indent=2)
        if frames:
            Image.fromarray(frames[0]).save(os.path.join(args.save_dir, "frame_first.png"))
            Image.fromarray(frames[-1]).save(os.path.join(args.save_dir, "frame_last.png"))


if __name__ == "__main__":
    main()
