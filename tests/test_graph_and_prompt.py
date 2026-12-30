from __future__ import annotations

import pytest

from spriteflow.graph_builder import compile_asset_workflow, expand_xyz_grid
from spriteflow.models import AssetSpec, ControlConfig, LoraSlot
from spriteflow.prompt_compiler import PromptCompiler, load_style_bundle


def test_prompt_compiler_lora_compat_and_clip_skip():
    presets, lora_reg = load_style_bundle("presets/game_styles.yaml")
    compiler = PromptCompiler(lora_registry=lora_reg)

    spec = AssetSpec(
        asset_id="npc_01",
        category="portrait",
        name="银霜司祭",
        preset="mmo_cel_portrait",
        description="银色齐肩发，紫瞳，冰晶法杖",
        loras=[
            LoraSlot(name="cel_lineart_xl.safetensors", strength_model=0.8, strength_clip=0.7),
            LoraSlot(name="legacy_chibi_sd15.safetensors", strength_model=0.6, strength_clip=0.6),
        ],
    )
    compiled = compiler.compile(spec, presets["mmo_cel_portrait"])

    assert compiled.clip_skip == 2
    assert "cel_lineart" in compiled.positive
    assert "silver hair" in compiled.positive
    assert len(compiled.warnings) == 1
    assert "legacy_chibi_sd15.safetensors" in compiled.warnings[0]


def test_graph_builder_dual_format_with_controls_and_hires():
    presets, lora_reg = load_style_bundle("presets/game_styles.yaml")
    compiler = PromptCompiler(lora_registry=lora_reg)
    spec = AssetSpec(
        asset_id="npc_ctrl",
        category="portrait",
        name="控图角色",
        preset="mmo_cel_portrait",
        description="银发立绘",
        control=ControlConfig(
            mode="openpose",
            control_image="pose_ref.png",
            ipadapter_image="char_sheet.png",
        ),
    )
    prompt = compiler.compile(spec, presets["mmo_cel_portrait"])
    wf = compile_asset_workflow(spec, presets["mmo_cel_portrait"], prompt, seed=777, enable_refine=True)

    class_types = [node["class_type"] for node in wf.prompt_dag.values()]
    assert "CheckpointLoaderSimple" in class_types
    assert "CLIPSetLastLayer" in class_types
    assert "LoraLoader" in class_types
    assert "IPAdapter" in class_types
    assert "ControlNetApplyAdvanced" in class_types
    assert "VAEDecodeTiled" in class_types
    assert "UpscaleModelLoader" in class_types
    assert class_types.count("KSampler") == 2

    canvas = wf.canvas_workflow
    assert canvas["last_node_id"] == len(wf.prompt_dag)
    assert len(canvas["nodes"]) == len(wf.prompt_dag)
    assert len(canvas["links"]) >= 12


def test_xyz_grid_expansion_and_cap():
    presets, lora_reg = load_style_bundle("presets/game_styles.yaml")
    compiler = PromptCompiler(lora_registry=lora_reg)
    spec = AssetSpec(asset_id="grid_test", name="网格测试", preset="mmo_cel_portrait", description="银发立绘")
    prompt = compiler.compile(spec, presets["mmo_cel_portrait"])

    cells = expand_xyz_grid(
        presets["mmo_cel_portrait"],
        prompt,
        x_axis="cfg",
        x_values=["4.5", "6.0"],
        y_axis="lora",
        y_values=["0.4", "0.8", "1.0"],
        fixed_seed=999,
    )
    assert len(cells) == 6
    assert cells[-1][1].cfg == 6.0
    assert cells[-1][2].active_loras[0].strength_model == 1.0
    assert cells[-1][1].hires_steps == 0

    with pytest.raises(ValueError, match="exceed safety cap"):
        expand_xyz_grid(
            presets["mmo_cel_portrait"],
            prompt,
            x_axis="cfg",
            x_values=[str(i) for i in range(6)],
            y_axis="steps",
            y_values=[str(i) for i in range(5)],
            max_cells=24,
        )
