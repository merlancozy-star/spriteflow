from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, Field


class LoraSlot(BaseModel):
    name: str
    strength_model: float = 0.75
    strength_clip: float = 0.75
    base_model: str = ""
    trigger_words: list[str] = Field(default_factory=list)


class ControlConfig(BaseModel):
    mode: Literal["none", "canny", "openpose"] = "none"
    control_image: str = ""
    strength: float = 0.65
    ipadapter_image: str = ""
    ipadapter_weight: float = 0.55
    inpaint_source: str = ""
    inpaint_mask: str = ""
    inpaint_denoise: float = 0.48
    mask_feather: int = 5


class StylePreset(BaseModel):
    key: str
    title: str
    checkpoint: str
    base_arch: Literal["sdxl", "illustrious", "sd15"] = "illustrious"
    width: int = 832
    height: int = 1216
    steps: int = 24
    cfg: float = 5.5
    sampler_name: str = "euler_ancestral"
    scheduler: str = "normal"
    clip_skip: int = 0  # 0 = auto resolve by architecture
    hires_scale: float = 1.5
    hires_steps: int = 16
    hires_denoise: float = 0.28
    upscale_target: int = 2048
    upscale_model: str = "RealESRGAN_x4plus_anime_6B.pth"
    tiled_vae: bool = True
    cutout_alpha: bool = False
    quality_tags: list[str] = Field(default_factory=list)
    negative_tags: list[str] = Field(default_factory=list)
    default_loras: list[LoraSlot] = Field(default_factory=list)


class AssetSpec(BaseModel):
    asset_id: str
    category: Literal["portrait", "icon", "sheet"] = "portrait"
    name: str
    preset: str = "mmo_cel_portrait"
    description: str
    seed: int = 102401
    loras: list[LoraSlot] = Field(default_factory=list)
    cutout_alpha: bool | None = None
    control: ControlConfig = Field(default_factory=ControlConfig)

    def spec_hash(self, preset_obj: StylePreset) -> str:
        payload = {
            "asset_id": self.asset_id,
            "category": self.category,
            "preset": preset_obj.model_dump(),
            "description": self.description,
            "seed": self.seed,
            "loras": [slot.model_dump() for slot in self.loras],
            "cutout_alpha": self.cutout_alpha,
            "control": self.control.model_dump(),
        }
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:20]


class CompiledPrompt(BaseModel):
    positive: str
    negative: str
    clip_skip: int
    active_loras: list[LoraSlot] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    compiler_source: Literal["llm", "rule_fallback"] = "rule_fallback"


class CompiledWorkflow(BaseModel):
    prompt_dag: dict[str, dict[str, Any]]
    canvas_workflow: dict[str, Any]
    output_node_id: str
    stage_summary: list[str] = Field(default_factory=list)


class QAReport(BaseModel):
    passed: bool
    width: int
    height: int
    mean_luma: float
    std_luma: float
    dynamic_range: float
    reason: str = "ok"


class ExportedSlices(BaseModel):
    master_png: str
    bust_512_png: str | None = None
    icon_128_png: str | None = None
    workflow_json: str
    sidecar_json: str


class JobRecord(BaseModel):
    job_id: str
    batch_id: str
    asset_id: str
    spec_hash: str
    status: Literal["PENDING", "RUNNING", "QA_RETRY", "SUCCEEDED", "FAILED"]
    attempts: int = 0
    max_retries: int = 2
    final_seed: int = 0
    warnings: list[str] = Field(default_factory=list)
    qa_reason: str = ""
    outputs: dict[str, Any] = Field(default_factory=dict)
