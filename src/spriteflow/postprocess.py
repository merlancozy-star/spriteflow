from __future__ import annotations

import io
import json
import math
from collections import deque
from pathlib import Path
from typing import Any

from PIL import Image, ImageStat, PngImagePlugin

from .models import ExportedSlices, QAReport


def inspect_image_quality(
    img_bytes: bytes,
    min_width: int = 64,
    min_height: int = 64,
    black_threshold: float = 5.0,
    white_threshold: float = 250.0,
    min_std_luma: float = 4.0,
) -> QAReport:
    try:
        with Image.open(io.BytesIO(img_bytes)) as im:
            w, h = im.size
            gray = im.convert("L")
            stat = ImageStat.Stat(gray)
            mean_luma = float(stat.mean[0])
            std_luma = float(stat.stddev[0])
            lo, hi = gray.getextrema()
            dyn_range = float(hi - lo)
    except Exception as exc:
        return QAReport(
            passed=False,
            width=0,
            height=0,
            mean_luma=0.0,
            std_luma=0.0,
            dynamic_range=0.0,
            reason=f"corrupt_image:{type(exc).__name__}",
        )

    if w < min_width or h < min_height:
        return QAReport(
            passed=False,
            width=w,
            height=h,
            mean_luma=round(mean_luma, 2),
            std_luma=round(std_luma, 2),
            dynamic_range=dyn_range,
            reason=f"dimension_too_small:{w}x{h}",
        )
    if math.isnan(mean_luma) or mean_luma < black_threshold:
        return QAReport(
            passed=False,
            width=w,
            height=h,
            mean_luma=round(mean_luma, 2),
            std_luma=round(std_luma, 2),
            dynamic_range=dyn_range,
            reason="black_or_nan_frame",
        )
    if mean_luma > white_threshold and std_luma < min_std_luma:
        return QAReport(
            passed=False,
            width=w,
            height=h,
            mean_luma=round(mean_luma, 2),
            std_luma=round(std_luma, 2),
            dynamic_range=dyn_range,
            reason="overexposed_blank_frame",
        )
    if std_luma < min_std_luma or dyn_range < 12.0:
        return QAReport(
            passed=False,
            width=w,
            height=h,
            mean_luma=round(mean_luma, 2),
            std_luma=round(std_luma, 2),
            dynamic_range=dyn_range,
            reason="low_entropy_flat_collapse",
        )

    return QAReport(
        passed=True,
        width=w,
        height=h,
        mean_luma=round(mean_luma, 2),
        std_luma=round(std_luma, 2),
        dynamic_range=dyn_range,
        reason="ok",
    )


def cutout_solid_background(im: Image.Image, tolerance: int = 28) -> Image.Image:
    """Corner-seeded flood fill background keying + edge alpha defringing for game icons/sprites."""
    rgba = im.convert("RGBA")
    w, h = rgba.size
    px = rgba.load()
    if px is None:
        return rgba

    corners = [px[0, 0], px[w - 1, 0], px[0, h - 1], px[w - 1, h - 1]]
    bg_r = sum(c[0] for c in corners) // 4
    bg_g = sum(c[1] for c in corners) // 4
    bg_b = sum(c[2] for c in corners) // 4
    tol_sq = tolerance * tolerance * 3
    soft_sq = (tolerance + 16) * (tolerance + 16) * 3

    visited = bytearray(w * h)
    q: deque[tuple[int, int]] = deque()
    for sx, sy in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)):
        idx = sy * w + sx
        if not visited[idx]:
            visited[idx] = 1
            q.append((sx, sy))

    while q:
        x, y = q.popleft()
        r, g, b, a = px[x, y]
        dist_sq = (r - bg_r) ** 2 + (g - bg_g) ** 2 + (b - bg_b) ** 2
        if dist_sq <= tol_sq:
            px[x, y] = (r, g, b, 0)
            for nx, ny in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                if 0 <= nx < w and 0 <= ny < h:
                    nidx = ny * w + nx
                    if not visited[nidx]:
                        visited[nidx] = 1
                        q.append((nx, ny))
        elif dist_sq <= soft_sq:
            # Edge feathering & background color decontamination (defringing)
            ratio = (dist_sq - tol_sq) / float(max(1, soft_sq - tol_sq))
            new_a = max(0, min(a, int(round(255 * ratio))))
            px[x, y] = (r, g, b, new_a)

    return rgba


def _crop_upper_square(im: Image.Image, target_size: int) -> Image.Image:
    w, h = im.size
    side = min(w, h)
    left = (w - side) // 2
    # Focus on upper-middle bust/head area for character portraits, center for square icons
    top = max(0, int(h * 0.06)) if h > w * 1.15 else (h - side) // 2
    if top + side > h:
        top = h - side
    cropped = im.crop((left, top, left + side, top + side))
    return cropped.resize((target_size, target_size), Image.Resampling.LANCZOS)


def export_game_asset_slices(
    img_bytes: bytes,
    out_dir: str | Path,
    asset_id: str,
    category: str,
    cutout_alpha: bool,
    recipe_metadata: dict[str, Any],
    prompt_dag: dict[str, Any],
    canvas_workflow: dict[str, Any],
) -> ExportedSlices:
    target_dir = Path(out_dir) / asset_id
    target_dir.mkdir(parents=True, exist_ok=True)

    with Image.open(io.BytesIO(img_bytes)) as raw_im:
        work_im = cutout_solid_background(raw_im) if cutout_alpha else raw_im.convert("RGBA")

        pnginfo = PngImagePlugin.PngInfo()
        pnginfo.add_text("spriteflow_recipe", json.dumps(recipe_metadata, ensure_ascii=False))
        pnginfo.add_text("prompt", json.dumps(prompt_dag, ensure_ascii=False))
        pnginfo.add_text("workflow", json.dumps(canvas_workflow, ensure_ascii=False))

        master_path = target_dir / f"{asset_id}_master.png"
        work_im.save(master_path, format="PNG", pnginfo=pnginfo)

        bust_path: Path | None = None
        if category in ("portrait", "sheet"):
            bust_im = _crop_upper_square(work_im, 512)
            bust_path = target_dir / f"{asset_id}_bust_512.png"
            bust_im.save(bust_path, format="PNG", pnginfo=pnginfo)

        icon_im = _crop_upper_square(work_im, 128)
        icon_path = target_dir / f"{asset_id}_icon_128.png"
        icon_im.save(icon_path, format="PNG", pnginfo=pnginfo)

    wf_path = target_dir / f"{asset_id}_workflow.json"
    wf_path.write_text(json.dumps(canvas_workflow, indent=2, ensure_ascii=False), encoding="utf-8")

    sidecar_path = target_dir / f"{asset_id}_recipe.json"
    sidecar_path.write_text(json.dumps(recipe_metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    return ExportedSlices(
        master_png=str(master_path),
        bust_512_png=str(bust_path) if bust_path else None,
        icon_128_png=str(icon_path),
        workflow_json=str(wf_path),
        sidecar_json=str(sidecar_path),
    )


def extract_png_recipe(png_path: str | Path) -> dict[str, Any]:
    """Reverse-parses embedded SpriteFlow or native ComfyUI sampling parameters from an original PNG."""
    p = Path(png_path)
    with Image.open(p) as im:
        info = dict(im.info or {})

    if "spriteflow_recipe" in info:
        return json.loads(info["spriteflow_recipe"])

    if "prompt" in info:
        dag = json.loads(info["prompt"])
        extracted: dict[str, Any] = {"source": "comfyui_png_prompt", "loras": []}
        for node in dag.values():
            ctype = node.get("class_type", "")
            inputs = node.get("inputs", {})
            if ctype == "CheckpointLoaderSimple":
                extracted["checkpoint"] = inputs.get("ckpt_name")
            elif ctype == "LoraLoader":
                extracted["loras"].append(
                    {
                        "name": inputs.get("lora_name"),
                        "strength_model": inputs.get("strength_model"),
                        "strength_clip": inputs.get("strength_clip"),
                    }
                )
            elif ctype == "KSampler" and "seed" not in extracted:
                extracted.update(
                    {
                        "seed": inputs.get("seed"),
                        "steps": inputs.get("steps"),
                        "cfg": inputs.get("cfg"),
                        "sampler_name": inputs.get("sampler_name"),
                        "scheduler": inputs.get("scheduler"),
                    }
                )
        return extracted

    sidecar = p.with_name(p.stem.replace("_master", "") + "_recipe.json")
    if sidecar.exists():
        return json.loads(sidecar.read_text(encoding="utf-8"))
    raise ValueError(f"No SpriteFlow or ComfyUI recipe metadata found in {p.name}")
