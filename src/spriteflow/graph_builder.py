from __future__ import annotations

import itertools
from typing import Any

from .models import AssetSpec, CompiledPrompt, CompiledWorkflow, LoraSlot, StylePreset


def _round16(value: float) -> int:
    return max(64, int(round(value / 16.0)) * 16)


class GraphBuilder:
    """Dual-format ComfyUI compiler producing both `/prompt` API DAG and frontend canvas JSON."""

    def __init__(self) -> None:
        self.dag: dict[str, dict[str, Any]] = {}
        self.canvas_nodes: list[dict[str, Any]] = []
        self.canvas_links: list[list[Any]] = []
        self._next_id = 1

    def add_node(
        self,
        class_type: str,
        pos: tuple[int, int],
        outputs: list[tuple[str, str]],
        size: tuple[int, int] = (280, 140),
        **inputs: Any,
    ) -> str:
        node_id = str(self._next_id)
        self._next_id += 1
        self.dag[node_id] = {"class_type": class_type, "inputs": inputs}

        input_slots: list[dict[str, Any]] = []
        widgets_values: list[Any] = []
        for key, val in inputs.items():
            if isinstance(val, list) and len(val) == 2 and isinstance(val[0], str) and isinstance(val[1], int):
                src_id = int(val[0])
                src_slot = val[1]
                src_node = next(n for n in self.canvas_nodes if n["id"] == src_id)
                out_type = src_node["outputs"][src_slot]["type"]
                link_id = len(self.canvas_links) + 1
                self.canvas_links.append([link_id, src_id, src_slot, int(node_id), len(input_slots), out_type])
                src_node["outputs"][src_slot]["links"].append(link_id)
                input_slots.append({"name": key, "type": out_type, "link": link_id})
            else:
                widgets_values.append(val)

        out_slots = [
            {"name": name, "type": typ, "links": [], "slot_index": idx}
            for idx, (name, typ) in enumerate(outputs)
        ]
        self.canvas_nodes.append(
            {
                "id": int(node_id),
                "type": class_type,
                "pos": [pos[0], pos[1]],
                "size": [size[0], size[1]],
                "flags": {},
                "order": len(self.canvas_nodes),
                "mode": 0,
                "inputs": input_slots,
                "outputs": out_slots,
                "properties": {"Node name for S&R": class_type},
                "widgets_values": widgets_values,
            }
        )
        return node_id

    def export_canvas(self) -> dict[str, Any]:
        return {
            "last_node_id": self._next_id - 1,
            "last_link_id": len(self.canvas_links),
            "nodes": self.canvas_nodes,
            "links": self.canvas_links,
            "groups": [],
            "config": {},
            "extra": {"generator": "SpriteFlow GraphBuilder"},
            "version": 0.4,
        }


def compile_asset_workflow(
    spec: AssetSpec,
    preset: StylePreset,
    compiled_prompt: CompiledPrompt,
    seed: int | None = None,
    enable_refine: bool = True,
) -> CompiledWorkflow:
    gb = GraphBuilder()
    run_seed = spec.seed if seed is None else seed
    stages: list[str] = ["base_txt2img"]

    ckpt = gb.add_node(
        "CheckpointLoaderSimple",
        (40, 80),
        [("MODEL", "MODEL"), ("CLIP", "CLIP"), ("VAE", "VAE")],
        ckpt_name=preset.checkpoint,
    )
    model_ref: list[Any] = [ckpt, 0]
    clip_ref: list[Any] = [ckpt, 1]
    vae_ref: list[Any] = [ckpt, 2]

    if compiled_prompt.clip_skip > 1:
        clip_layer = gb.add_node(
            "CLIPSetLastLayer",
            (360, 40),
            [("CLIP", "CLIP")],
            clip=clip_ref,
            stop_at_clip_layer=-compiled_prompt.clip_skip,
        )
        clip_ref = [clip_layer, 0]

    for idx, slot in enumerate(compiled_prompt.active_loras):
        lora_node = gb.add_node(
            "LoraLoader",
            (360, 160 + idx * 130),
            [("MODEL", "MODEL"), ("CLIP", "CLIP")],
            model=model_ref,
            clip=clip_ref,
            lora_name=slot.name,
            strength_model=slot.strength_model,
            strength_clip=slot.strength_clip,
        )
        model_ref = [lora_node, 0]
        clip_ref = [lora_node, 1]

    if spec.control.ipadapter_image:
        ipa_loader = gb.add_node(
            "IPAdapterUnifiedLoader",
            (680, 20),
            [("MODEL", "MODEL"), ("IPADAPTER", "IPADAPTER")],
            model=model_ref,
            preset="PLUS (high strength)",
        )
        ref_img = gb.add_node(
            "LoadImage",
            (680, 160),
            [("IMAGE", "IMAGE"), ("MASK", "MASK")],
            image=spec.control.ipadapter_image,
        )
        ipa_apply = gb.add_node(
            "IPAdapter",
            (980, 60),
            [("MODEL", "MODEL")],
            model=[ipa_loader, 0],
            ipadapter=[ipa_loader, 1],
            image=[ref_img, 0],
            weight=spec.control.ipadapter_weight,
            start_at=0.0,
            end_at=1.0,
            weight_type="standard",
        )
        model_ref = [ipa_apply, 0]
        stages.append("ipadapter_ref")

    pos_cond = gb.add_node(
        "CLIPTextEncode",
        (680, 320),
        [("CONDITIONING", "CONDITIONING")],
        clip=clip_ref,
        text=compiled_prompt.positive,
    )
    neg_cond = gb.add_node(
        "CLIPTextEncode",
        (680, 480),
        [("CONDITIONING", "CONDITIONING")],
        clip=clip_ref,
        text=compiled_prompt.negative,
    )
    pos_ref: list[Any] = [pos_cond, 0]
    neg_ref: list[Any] = [neg_cond, 0]

    if spec.control.mode != "none" and spec.control.control_image:
        cn_name = "control_canny_xl.safetensors" if spec.control.mode == "canny" else "control_openpose_xl.safetensors"
        cn_loader = gb.add_node("ControlNetLoader", (980, 260), [("CONTROL_NET", "CONTROL_NET")], control_net_name=cn_name)
        cn_img = gb.add_node("LoadImage", (980, 380), [("IMAGE", "IMAGE"), ("MASK", "MASK")], image=spec.control.control_image)
        cn_apply = gb.add_node(
            "ControlNetApplyAdvanced",
            (1260, 300),
            [("positive", "CONDITIONING"), ("negative", "CONDITIONING")],
            positive=pos_ref,
            negative=neg_ref,
            control_net=[cn_loader, 0],
            image=[cn_img, 0],
            strength=spec.control.strength,
            start_percent=0.0,
            end_percent=0.9,
        )
        pos_ref = [cn_apply, 0]
        neg_ref = [cn_apply, 1]
        stages.append(f"controlnet_{spec.control.mode}")

    if spec.control.inpaint_source and spec.control.inpaint_mask:
        src_img = gb.add_node("LoadImage", (980, 540), [("IMAGE", "IMAGE"), ("MASK", "MASK")], image=spec.control.inpaint_source)
        msk_img = gb.add_node("LoadImageMask", (980, 680), [("MASK", "MASK")], image=spec.control.inpaint_mask, channel="red")
        feathered = gb.add_node("FeatherMask", (1240, 680), [("MASK", "MASK")], mask=[msk_img, 0], left=spec.control.mask_feather, top=spec.control.mask_feather, right=spec.control.mask_feather, bottom=spec.control.mask_feather)
        latent_node = gb.add_node("VAEEncodeForInpaint", (1240, 540), [("LATENT", "LATENT")], pixels=[src_img, 0], vae=vae_ref, mask=[feathered, 0], grow_mask_by=6)
        base_denoise = spec.control.inpaint_denoise
        stages[0] = "mask_inpaint"
    else:
        latent_node = gb.add_node(
            "EmptyLatentImage",
            (980, 560),
            [("LATENT", "LATENT")],
            width=_round16(preset.width),
            height=_round16(preset.height),
            batch_size=1,
        )
        base_denoise = 1.0

    sampler_1 = gb.add_node(
        "KSampler",
        (1520, 320),
        [("LATENT", "LATENT")],
        model=model_ref,
        positive=pos_ref,
        negative=neg_ref,
        latent_image=[latent_node, 0],
        seed=run_seed,
        steps=preset.steps,
        cfg=preset.cfg,
        sampler_name=preset.sampler_name,
        scheduler=preset.scheduler,
        denoise=base_denoise,
    )

    decode_cls = "VAEDecodeTiled" if preset.tiled_vae else "VAEDecode"
    decode_kwargs: dict[str, Any] = {"samples": [sampler_1, 0], "vae": vae_ref}
    if preset.tiled_vae:
        decode_kwargs["tile_size"] = 512
    img_ref_node = gb.add_node(decode_cls, (1820, 320), [("IMAGE", "IMAGE")], **decode_kwargs)
    final_img_ref: list[Any] = [img_ref_node, 0]

    if enable_refine and preset.hires_scale > 1.0 and preset.hires_steps > 0:
        scaled_img = gb.add_node(
            "ImageScale",
            (2100, 320),
            [("IMAGE", "IMAGE")],
            image=final_img_ref,
            upscale_method="lanczos",
            width=_round16(preset.width * preset.hires_scale),
            height=_round16(preset.height * preset.hires_scale),
            crop="disabled",
        )
        encode_cls = "VAEEncodeTiled" if preset.tiled_vae else "VAEEncode"
        encode_kwargs: dict[str, Any] = {"pixels": [scaled_img, 0], "vae": vae_ref}
        if preset.tiled_vae:
            encode_kwargs["tile_size"] = 512
        hi_latent = gb.add_node(encode_cls, (2360, 320), [("LATENT", "LATENT")], **encode_kwargs)
        sampler_2 = gb.add_node(
            "KSampler",
            (2620, 320),
            [("LATENT", "LATENT")],
            model=model_ref,
            positive=pos_ref,
            negative=neg_ref,
            latent_image=[hi_latent, 0],
            seed=run_seed + 1,
            steps=preset.hires_steps,
            cfg=preset.cfg,
            sampler_name=preset.sampler_name,
            scheduler=preset.scheduler,
            denoise=preset.hires_denoise,
        )
        hi_decode_kwargs: dict[str, Any] = {"samples": [sampler_2, 0], "vae": vae_ref}
        if preset.tiled_vae:
            hi_decode_kwargs["tile_size"] = 512
        hi_decoded = gb.add_node(decode_cls, (2880, 320), [("IMAGE", "IMAGE")], **hi_decode_kwargs)
        final_img_ref = [hi_decoded, 0]
        stages.append(f"hires_{preset.hires_scale}x")

    if enable_refine and preset.upscale_target > 0 and preset.upscale_model:
        up_loader = gb.add_node(
            "UpscaleModelLoader",
            (3140, 180),
            [("UPSCALE_MODEL", "UPSCALE_MODEL")],
            model_name=preset.upscale_model,
        )
        up_raw = gb.add_node(
            "ImageUpscaleWithModel",
            (3140, 320),
            [("IMAGE", "IMAGE")],
            upscale_model=[up_loader, 0],
            image=final_img_ref,
        )
        aspect = preset.width / float(preset.height)
        if aspect >= 1.0:
            tw, th = preset.upscale_target, _round16(preset.upscale_target / aspect)
        else:
            tw, th = _round16(preset.upscale_target * aspect), preset.upscale_target
        resized = gb.add_node(
            "ImageScale",
            (3400, 320),
            [("IMAGE", "IMAGE")],
            image=[up_raw, 0],
            upscale_method="lanczos",
            width=tw,
            height=th,
            crop="disabled",
        )
        final_img_ref = [resized, 0]
        stages.append(f"upscale_{preset.upscale_target}")

    save_node = gb.add_node(
        "SaveImage",
        (3660, 320),
        [],
        images=final_img_ref,
        filename_prefix=f"spriteflow_{spec.asset_id}",
    )

    return CompiledWorkflow(
        prompt_dag=gb.dag,
        canvas_workflow=gb.export_canvas(),
        output_node_id=save_node,
        stage_summary=stages,
    )


def expand_xyz_grid(
    base_preset: StylePreset,
    base_prompt: CompiledPrompt,
    x_axis: str,
    x_values: list[str],
    y_axis: str,
    y_values: list[str],
    fixed_seed: int = 123456,
    max_cells: int = 24,
) -> list[tuple[dict[str, Any], StylePreset, CompiledPrompt, int]]:
    pairs = list(itertools.product(x_values, y_values))
    if len(pairs) > max_cells:
        raise ValueError(f"XYZ grid cells ({len(pairs)}) exceed safety cap ({max_cells})")

    cells: list[tuple[dict[str, Any], StylePreset, CompiledPrompt, int]] = []
    for xv, yv in pairs:
        p_copy = base_preset.model_copy(deep=True)
        # XYZ comparison runs fast draft stage only with identical seed
        p_copy.hires_scale = 1.0
        p_copy.hires_steps = 0
        p_copy.upscale_target = 0
        c_copy = base_prompt.model_copy(deep=True)
        cell_seed = fixed_seed

        for axis, raw_val in ((x_axis, xv), (y_axis, yv)):
            ax = axis.strip().lower()
            if ax == "cfg":
                p_copy.cfg = float(raw_val)
            elif ax == "steps":
                p_copy.steps = int(raw_val)
            elif ax == "sampler":
                p_copy.sampler_name = raw_val.strip()
            elif ax == "seed":
                cell_seed = int(raw_val)
            elif ax == "lora":
                strength = float(raw_val)
                if c_copy.active_loras:
                    c_copy.active_loras[0] = LoraSlot(
                        **{
                            **c_copy.active_loras[0].model_dump(),
                            "strength_model": strength,
                            "strength_clip": strength,
                        }
                    )
        label = {x_axis: xv, y_axis: yv, "seed": cell_seed}
        cells.append((label, p_copy, c_copy, cell_seed))
    return cells
