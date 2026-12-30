from __future__ import annotations

import io
from pathlib import Path
from PIL import Image, ImageDraw

from spriteflow.postprocess import (
    cutout_solid_background,
    export_game_asset_slices,
    extract_png_recipe,
    inspect_image_quality,
)


def _encode_png(im: Image.Image) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def test_auto_qa_rejects_black_and_flat_frames():
    black_bytes = _encode_png(Image.new("RGB", (256, 256), (2, 2, 2)))
    rep_black = inspect_image_quality(black_bytes)
    assert not rep_black.passed
    assert rep_black.reason == "black_or_nan_frame"

    flat_bytes = _encode_png(Image.new("RGB", (256, 256), (128, 130, 129)))
    rep_flat = inspect_image_quality(flat_bytes)
    assert not rep_flat.passed
    assert rep_flat.reason == "low_entropy_flat_collapse"


def test_alpha_cutout_multi_spec_slicing_and_png_recipe_roundtrip(tmp_path: Path):
    im = Image.new("RGB", (832, 1216), (240, 242, 245))
    draw = ImageDraw.Draw(im)
    draw.ellipse((200, 180, 632, 920), fill=(72, 96, 190), outline=(220, 180, 90), width=8)
    raw_bytes = _encode_png(im)

    qa = inspect_image_quality(raw_bytes)
    assert qa.passed

    cut = cutout_solid_background(im)
    # Corner background becomes fully transparent while center foreground stays opaque
    assert cut.getpixel((0, 0))[3] == 0
    assert cut.getpixel((416, 500))[3] == 255

    recipe = {"asset_id": "hero_01", "seed": 424242, "checkpoint": "illustriousXL_v10.safetensors", "cfg": 5.5}
    slices = export_game_asset_slices(
        img_bytes=raw_bytes,
        out_dir=tmp_path,
        asset_id="hero_01",
        category="portrait",
        cutout_alpha=True,
        recipe_metadata=recipe,
        prompt_dag={"1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "illustriousXL_v10.safetensors"}}},
        canvas_workflow={"nodes": [], "links": []},
    )

    with Image.open(slices.bust_512_png) as bust_im:
        assert bust_im.size == (512, 512)
    with Image.open(slices.icon_128_png) as icon_im:
        assert icon_im.size == (128, 128)
        assert icon_im.mode == "RGBA"

    parsed = extract_png_recipe(slices.master_png)
    assert parsed["seed"] == 424242
    assert parsed["asset_id"] == "hero_01"
