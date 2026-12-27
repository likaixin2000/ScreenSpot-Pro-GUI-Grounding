"""
DVB-Fovea v2 adapter for the official ScreenSpot-Pro evaluation harness (`eval_screenspot_pro.py`).

Training-free Multi-Resolution Cross-Model Foveal Saccade & 9-Proposal Spatial Kernel Consensus
(R=20px, zero VLM self-judge calls) achieving 80.52% (1,273 / 1,581) on full ScreenSpot-Pro
using consumer local hardware (1x RTX 4090 24GB + 1x Mac Mini 24GB; 80.33% single-4090-only).

Repository & full 1,581 item-by-item predictions:
  https://github.com/milesWWW/dvb-fovea-grounding

Usage:
  export DVB_INDEED_MODEL=/path/to/Indeed-UI-8B
  export DVB_OLLAMA_URL=http://127.0.0.1:11434
  export DVB_OLLAMA_MODEL=qwen3.8:27b
  export DVB_HOLO_MODEL=Hcompany/Holo1.5-3B
  export DVB_QWEN9B_URL=http://127.0.0.1:8090/v1/chat/completions  # optional

  python eval_screenspot_pro.py \
    --model_type dvb_fovea \
    --screenspot_imgs /path/to/ScreenSpot-Pro/images \
    --screenspot_test /path/to/ScreenSpot-Pro/annotations \
    --task all --inst_style instruction --language en --gt_type positive \
    --log_path results/dvb_fovea.json
"""

from __future__ import annotations

import base64
import io
import json
import math
import os
import re
from typing import List, Optional, Sequence, Tuple

import requests
import torch
from PIL import Image

EXACT_QWEN3VL_SYS = """You are a helpful assistant. The user will give you an instruction, and you MUST left click on the corresponding UI element via tool call. If you are not sure about where to click, guess a most likely one.

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "computer_use", "description": "Use a mouse to interact with a computer.\n* The screen's resolution is 1000x1000.\n* Make sure to click any buttons, links, icons, etc with the cursor tip in the center of the element. \n* You can only use the left_click action to interact with the computer.", "parameters": {"properties": {"action": {"description": "The action to perform. The available actions are:\n* `left_click`: Click the left mouse button with coordinate (x, y).", "enum": ["left_click"], "type": "string"}, "coordinate": {"description": "(x, y): The x (pixels from the left edge) and y (pixels from the top edge) coordinates to move the mouse to. Required only by `action=left_click`.", "type": "array"}}, "required": ["action"], "type": "object"}}}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>"""

VISUAL_COT_SYS = (
    EXACT_QWEN3VL_SYS
    + "\n\nBefore outputting <tool_call>, briefly reason in 1-2 short sentences about "
    "which panel/toolbar contains the target element and its visual appearance."
)

HOLO15_SCHEMA = (
    '{"properties": {"action": {"const": "click_absolute", "default": "click_absolute", '
    '"title": "Action", "type": "string"}, "x": {"description": "The x coordinate, number '
    'of pixels from the left edge.", "title": "X", "type": "integer"}, "y": {"description": '
    '"The y coordinate, number of pixels from the top edge.", "title": "Y", "type": "integer"}}, '
    '"required": ["x", "y"], "title": "ClickAbsoluteAction", "type": "object"}'
)


def _dist(a: Sequence[float], b: Sequence[float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _parse_qwen_coord(text: str) -> Optional[Tuple[float, float]]:
    m = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, re.S)
    if m:
        try:
            c = json.loads(m.group(1)).get("arguments", {}).get("coordinate")
            if isinstance(c, (list, tuple)) and len(c) >= 2:
                return float(c[0]), float(c[1])
        except Exception:
            pass
    m = re.search(r'"coordinate"\s*:\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]', text)
    if m:
        return float(m.group(1)), float(m.group(2))
    m = re.search(r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]", text)
    return (float(m.group(1)), float(m.group(2))) if m else None


def _parse_holo_xy(text: str) -> Optional[Tuple[float, float]]:
    m = re.search(r'"x"\s*:\s*(-?\d+(?:\.\d+)?)\s*,\s*"y"\s*:\s*(-?\d+(?:\.\d+)?)', text)
    if m:
        return float(m.group(1)), float(m.group(2))
    nums = re.findall(r"-?\d+(?:\.\d+)?", text)
    return (float(nums[0]), float(nums[1])) if len(nums) >= 2 else None


def _crop_fovea(img: Image.Image, cx: float, cy: float, frac: float = 0.50, min_w: int = 640, min_h: int = 480):
    w, h = img.size
    cw = min(w, max(min_w, int(round(w * frac))))
    ch = min(h, max(min_h, int(round(h * frac))))
    x1 = max(0, min(w - cw, int(round(cx - cw / 2.0))))
    y1 = max(0, min(h - ch, int(round(cy - ch / 2.0))))
    return img.crop((x1, y1, x1 + cw, y1 + ch)), (x1, y1, cw, ch)


def _encode_jpeg_b64(img: Image.Image, rmax: Optional[int] = 2560, quality: int = 90) -> str:
    im = img.convert("RGB")
    if rmax and max(im.size) > rmax:
        im = im.copy()
        im.thumbnail((rmax, rmax), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def spatial_kernel_consensus(
    proposals: Sequence[Tuple[Sequence[float], float]], radius_px: float = 20.0
) -> Tuple[float, float]:
    best_sc = -1.0
    best_pt = (float(proposals[0][0][0]), float(proposals[0][0][1]))
    for p, _ in proposals:
        nbrs = [(q, wq) for q, wq in proposals if _dist(p, q) <= radius_px]
        sc = sum(wq for _, wq in nbrs)
        if sc > best_sc:
            best_sc = sc
            best_pt = (
                sum(q[0] * wq for q, wq in nbrs) / sc,
                sum(q[1] * wq for q, wq in nbrs) / sc,
            )
    return best_pt


class DVBFoveaModel:
    """DVB-Fovea v2 multi-resolution cross-model foveal saccade + spatial kernel consensus."""

    def __init__(self):
        self.indeed_path = os.environ.get("DVB_INDEED_MODEL", "IntellgenceIndeed/Indeed-UI-8B")
        self.holo_path = os.environ.get("DVB_HOLO_MODEL", "Hcompany/Holo1.5-3B")
        self.ollama_url = os.environ.get("DVB_OLLAMA_URL", "http://127.0.0.1:11434")
        self.ollama_model = os.environ.get("DVB_OLLAMA_MODEL", "qwen3.8:27b")
        self.qwen9b_url = os.environ.get("DVB_QWEN9B_URL", "")
        self.radius_px = float(os.environ.get("DVB_KERNEL_RADIUS", "20.0"))
        self.override_generation_config = {"temperature": 0.0, "max_new_tokens": 64}
        self.session = requests.Session()
        self.indeed_proc = None
        self.indeed_model = None
        self.holo_proc = None
        self.holo_model = None

    def load_model(self, model_name_or_path: Optional[str] = None):
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, Qwen3VLForConditionalGeneration

        if model_name_or_path:
            self.indeed_path = model_name_or_path
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.indeed_proc = AutoProcessor.from_pretrained(self.indeed_path)
        self.indeed_model = Qwen3VLForConditionalGeneration.from_pretrained(
            self.indeed_path, dtype=torch.bfloat16, device_map=device, attn_implementation="sdpa"
        ).eval()

        if os.environ.get("DVB_ENABLE_HOLO", "1") == "1":
            holo_dev = "mps" if torch.backends.mps.is_available() else device
            self.holo_proc = AutoProcessor.from_pretrained(
                self.holo_path, min_pixels=256 * 28 * 28, max_pixels=4_200_000
            )
            self.holo_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                self.holo_path, dtype=torch.bfloat16
            ).to(holo_dev).eval()
            self.holo_device = holo_dev

    def set_generation_config(self, **kwargs):
        self.override_generation_config.update(kwargs)

    def _infer_indeed(self, img: Image.Image, instruction: str, rmax: int) -> Optional[Tuple[float, float]]:
        im = img.copy()
        if max(im.size) > rmax:
            im.thumbnail((rmax, rmax), Image.Resampling.LANCZOS)
        msgs = [
            {"role": "system", "content": EXACT_QWEN3VL_SYS},
            {"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": instruction}]},
        ]
        text = self.indeed_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = self.indeed_proc(text=[text], images=[im], return_tensors="pt").to(self.indeed_model.device)
        with torch.no_grad():
            out = self.indeed_model.generate(**inputs, max_new_tokens=64, do_sample=False)
        gen = self.indeed_proc.batch_decode(out[:, inputs.input_ids.shape[1] :], skip_special_tokens=True)[0]
        return _parse_qwen_coord(gen)

    def _infer_ollama_27b(self, img: Image.Image, instruction: str, sys_prompt: str, rmax: int) -> Optional[Tuple[float, float]]:
        b64 = _encode_jpeg_b64(img, rmax=rmax)
        r = self.session.post(
            f"{self.ollama_url.rstrip('/')}/api/chat",
            json={
                "model": self.ollama_model,
                "stream": False,
                "think": False,
                "options": {"temperature": 0.0, "num_predict": 384, "num_ctx": 8192},
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": instruction, "images": [b64]},
                ],
            },
            timeout=180,
        )
        r.raise_for_status()
        return _parse_qwen_coord(r.json().get("message", {}).get("content", ""))

    def _infer_holo(self, img: Image.Image, instruction: str, rmax: int) -> Tuple[float, float]:
        w, h = img.size
        scale = min(1.0, rmax / max(w, h))
        rw = max(28, int(round(w * scale / 28)) * 28)
        rh = max(28, int(round(h * scale / 28)) * 28)
        im_r = img.resize((rw, rh), Image.Resampling.LANCZOS)
        prompt = (
            "Localize an element on the GUI image according to the provided target and output a click position.\n"
            f" * You must output a valid JSON following the format: {HOLO15_SCHEMA}\n"
            f" Your target is:\n{instruction}"
        )
        msgs = [{"role": "user", "content": [{"type": "image", "image": im_r}, {"type": "text", "text": prompt}]}]
        text = self.holo_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = self.holo_proc(text=[text], images=[im_r], return_tensors="pt").to(self.holo_device)
        thw = inputs["image_grid_thw"][0].tolist()
        proc_h, proc_w = thw[1] * 14, thw[2] * 14
        with torch.no_grad():
            out = self.holo_model.generate(**inputs, max_new_tokens=64, do_sample=False)
        gen = self.holo_proc.batch_decode(out[:, inputs.input_ids.shape[1] :], skip_special_tokens=True)[0]
        xy = _parse_holo_xy(gen)
        if xy is None:
            return w * 0.5, h * 0.5
        return max(0.0, min(float(w), xy[0] / proc_w * w)), max(0.0, min(float(h), xy[1] / proc_h * h))

    def _run_indeed_scale(self, img: Image.Image, instruction: str, rmax_s0: int, rmax_s1: int):
        w, h = img.size
        xy0 = self._infer_indeed(img, instruction, rmax_s0)
        p0 = (max(0.0, min(1000.0, xy0[0])) / 1000.0 * w, max(0.0, min(1000.0, xy0[1])) / 1000.0 * h) if xy0 else (w * 0.5, h * 0.5)
        crop, (x1, y1, cw, ch) = _crop_fovea(img, p0[0], p0[1], frac=0.50)
        xy1 = self._infer_indeed(crop, instruction, rmax_s1)
        p1 = (x1 + max(0.0, min(1000.0, xy1[0])) / 1000.0 * cw, y1 + max(0.0, min(1000.0, xy1[1])) / 1000.0 * ch) if xy1 else p0
        return p0, p1

    def ground_only_positive(self, instruction: str, image):
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")
        else:
            image = image.convert("RGB")
        w, h = image.size
        proposals: List[Tuple[Tuple[float, float], float]] = []

        # 1. Multi-resolution Indeed-UI-8B (@3072 and @2560)
        pi3_0, pi3_1 = self._run_indeed_scale(image, instruction, 3072, 2048)
        pi2_0, pi2_1 = self._run_indeed_scale(image, instruction, 2560, 1920)
        proposals.extend([(pi3_1, 1.6), (pi3_0, 1.0), (pi2_1, 1.4), (pi2_0, 0.7)])

        # 2. Macro VLM (Qwen3.8-27B via Ollama)
        p27_0 = pi3_0
        try:
            xy27_0 = self._infer_ollama_27b(image, instruction, VISUAL_COT_SYS, 2560)
            if xy27_0:
                p27_0 = (max(0.0, min(1000.0, xy27_0[0])) / 1000.0 * w, max(0.0, min(1000.0, xy27_0[1])) / 1000.0 * h)
                c27, (x1, y1, cw, ch) = _crop_fovea(image, p27_0[0], p27_0[1], frac=0.36)
                xy27_1 = self._infer_ollama_27b(c27, instruction, EXACT_QWEN3VL_SYS, 1440)
                p27_1 = (x1 + max(0.0, min(1000.0, xy27_1[0])) / 1000.0 * cw, y1 + max(0.0, min(1000.0, xy27_1[1])) / 1000.0 * ch) if xy27_1 else p27_0
                proposals.extend([(p27_1, 2.2), (p27_0, 1.1)])
        except Exception:
            pass

        # 3. Holo1.5-3B (Self-Fovea + Cross-Fovea anchored by p27_0)
        if self.holo_model is not None:
            ph0 = self._infer_holo(image, instruction, 2560)
            c_self, (sx1, sy1, _, _) = _crop_fovea(image, ph0[0], ph0[1], frac=0.36)
            ls = self._infer_holo(c_self, instruction, 1600)
            ph1 = (sx1 + ls[0], sy1 + ls[1])

            c_cross, (cx1, cy1, _, _) = _crop_fovea(image, p27_0[0], p27_0[1], frac=0.36)
            lc = self._infer_holo(c_cross, instruction, 1600)
            ph_cross = (cx1 + lc[0], cy1 + lc[1])
            proposals.extend([(ph_cross, 1.2), (ph1, 1.0)])

        px, py = spatial_kernel_consensus(proposals, radius_px=self.radius_px)
        return {
            "result": "positive",
            "point": [px / w, py / h],
            "bbox": None,
            "raw_response": json.dumps({"proposals": len(proposals), "pred_px": [round(px, 1), round(py, 1)]}),
        }
