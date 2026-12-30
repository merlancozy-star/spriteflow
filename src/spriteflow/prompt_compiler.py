from __future__ import annotations

import csv
import io
import os
import re
from pathlib import Path
from typing import Any

import httpx
import yaml

from .models import AssetSpec, CompiledPrompt, LoraSlot, StylePreset

# Deterministic bilingual game-art lexicon used when no remote LLM endpoint is configured.
CN_TO_TAGS: list[tuple[str, str]] = [
    ("银色齐肩发", "silver hair, shoulder-length hair"),
    ("银发", "silver hair"),
    ("红棕色短发", "reddish brown short hair"),
    ("胡须", "beard"),
    ("紫瞳", "purple eyes, detailed irises"),
    ("深黑大衣", "dark black long coat"),
    ("紫罗兰围巾", "violet scarf"),
    ("冰晶法杖", "ice crystal staff, frost magic particles"),
    ("微光冷色调", "cool rim lighting, soft winter atmosphere"),
    ("皮革围裙", "heavy leather blacksmith apron"),
    ("符文锻锤", "glowing rune warhammer"),
    ("暖光火星", "warm forge sparks, dramatic rim light"),
    ("立绘", "full body standing character portrait"),
    ("暗金锯齿短剑", "dark gold serrated dagger"),
    ("短匕", "ornate gothic dagger"),
    ("暗红微光", "subtle crimson glow"),
    ("哥特金属雕花护手", "gothic engraved metal crossguard"),
    ("青蓝色发光水晶瓶", "cyan glowing crystal potion flask"),
    ("银质炼金封口", "silver alchemical seal"),
    ("悬浮微粒", "floating arcane motes"),
    ("独立道具图标", "isolated single game item, clean silhouette"),
    ("独立药水图标", "isolated potion bottle icon, clean silhouette"),
]

CONFLICT_PAIRS: list[tuple[str, str]] = [
    ("character", "character"),
    ("text", "runic text"),
    ("dark", "too dark"),
    ("monochrome", "monochrome"),
]


def load_style_bundle(yaml_path: str | Path) -> tuple[dict[str, StylePreset], dict[str, dict[str, Any]]]:
    raw = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8")) or {}
    presets: dict[str, StylePreset] = {}
    for key, cfg in (raw.get("presets") or {}).items():
        loras = [LoraSlot(**item) for item in (cfg.get("default_loras") or [])]
        merged = {**cfg, "key": key, "default_loras": loras}
        presets[key] = StylePreset(**merged)
    lora_reg = raw.get("lora_registry") or {}
    return presets, lora_reg


def parse_lora_expr(expr: str, lora_registry: dict[str, dict[str, Any]] | None = None) -> list[LoraSlot]:
    if not expr or not expr.strip():
        return []
    reg = lora_registry or {}
    slots: list[LoraSlot] = []
    for token in re.split(r"[,;，；]+", expr.strip()):
        parts = [p.strip() for p in token.split(":") if p.strip()]
        if not parts:
            continue
        name = parts[0]
        sm = float(parts[1]) if len(parts) >= 2 else 0.75
        sc = float(parts[2]) if len(parts) >= 3 else sm
        meta = reg.get(name) or reg.get(Path(name).name) or {}
        slots.append(
            LoraSlot(
                name=name,
                strength_model=sm,
                strength_clip=sc,
                base_model=meta.get("base_model", ""),
                trigger_words=list(meta.get("trigger_words") or []),
            )
        )
    return slots


def load_asset_specs(path_or_text: str | Path, lora_registry: dict[str, dict[str, Any]] | None = None) -> list[AssetSpec]:
    if isinstance(path_or_text, Path) or (isinstance(path_or_text, str) and "\n" not in path_or_text and Path(path_or_text).exists()):
        p = Path(path_or_text)
        suffix = p.suffix.lower()
        content = p.read_text(encoding="utf-8")
    else:
        content = str(path_or_text)
        suffix = ".yaml" if content.lstrip().startswith(("-", "assets:")) else ".csv"

    if suffix in (".yaml", ".yml"):
        data = yaml.safe_load(content)
        items = data.get("assets", data) if isinstance(data, dict) else data
        specs: list[AssetSpec] = []
        for row in items or []:
            loras = row.get("loras") or []
            if isinstance(loras, str):
                loras = parse_lora_expr(loras, lora_registry)
            specs.append(AssetSpec(**{**row, "loras": loras}))
        return specs

    reader = csv.DictReader(io.StringIO(content.strip()))
    specs = []
    for row in reader:
        cutout_raw = (row.get("cutout_alpha") or "").strip().lower()
        cutout_val = None if cutout_raw == "" else cutout_raw in ("1", "true", "yes")
        specs.append(
            AssetSpec(
                asset_id=row["asset_id"].strip(),
                category=(row.get("category") or "portrait").strip(),  # type: ignore[arg-type]
                name=(row.get("name") or row["asset_id"]).strip(),
                preset=(row.get("preset") or "mmo_cel_portrait").strip(),
                description=(row.get("description") or "").strip(),
                seed=int(row.get("seed") or 102401),
                loras=parse_lora_expr(row.get("loras") or "", lora_registry),
                cutout_alpha=cutout_val,
            )
        )
    return specs


def resolve_clip_skip(preset: StylePreset) -> int:
    if preset.clip_skip in (1, 2):
        return preset.clip_skip
    low = preset.checkpoint.lower()
    if preset.base_arch in ("sd15", "illustrious") or any(k in low for k in ("illustrious", "wai", "noob", "pony")):
        return 2
    return 1


def check_lora_compatibility(preset: StylePreset, loras: list[LoraSlot]) -> list[str]:
    warnings: list[str] = []
    for slot in loras:
        if slot.strength_model == 0 and slot.strength_clip == 0:
            continue
        bm = slot.base_model.lower().strip()
        if not bm:
            continue
        mismatch = False
        if preset.base_arch in ("sdxl", "illustrious") and not any(k in bm for k in ("sdxl", "illustrious", "xl", "pony", "noob")):
            mismatch = True
        elif preset.base_arch == "sd15" and not any(k in bm for k in ("1.5", "sd15")):
            mismatch = True
        if mismatch:
            warnings.append(
                f"LoRA '{slot.name}' metadata base_model='{slot.base_model}' mismatches preset arch '{preset.base_arch}'"
            )
    return warnings


def _prune_conflicting_negatives(positive_tags: list[str], negative_tags: list[str]) -> list[str]:
    pos_low = " , ".join(positive_tags).lower()
    cleaned: list[str] = []
    for neg in negative_tags:
        n_low = neg.lower().strip()
        if any(pos_kw in pos_low and n_low == neg_kw for pos_kw, neg_kw in CONFLICT_PAIRS):
            continue
        if n_low and n_low not in pos_low:
            cleaned.append(neg.strip())
    return cleaned


class PromptCompiler:
    """Compiles planner Chinese/structured asset specs into standardized ComfyUI prompts."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str = "gpt-4o-mini",
        lora_registry: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        self.api_key = api_key or os.getenv("SPRITEFLOW_LLM_API_KEY") or ""
        self.base_url = (base_url or os.getenv("SPRITEFLOW_LLM_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.model = model
        self.lora_registry = lora_registry or {}

    def _enrich_loras(self, spec: AssetSpec, preset: StylePreset) -> list[LoraSlot]:
        raw_slots = spec.loras if spec.loras else list(preset.default_loras)
        enriched: list[LoraSlot] = []
        for slot in raw_slots:
            if slot.strength_model == 0 and slot.strength_clip == 0:
                continue
            meta = self.lora_registry.get(slot.name) or self.lora_registry.get(Path(slot.name).name) or {}
            enriched.append(
                LoraSlot(
                    name=slot.name,
                    strength_model=slot.strength_model,
                    strength_clip=slot.strength_clip,
                    base_model=slot.base_model or meta.get("base_model", ""),
                    trigger_words=slot.trigger_words or list(meta.get("trigger_words") or []),
                )
            )
        return enriched

    def _translate_rule_based(self, spec: AssetSpec) -> list[str]:
        desc = spec.description
        tags: list[str] = []
        remaining = desc
        for cn, en in CN_TO_TAGS:
            if cn in desc:
                tags.append(en)
                remaining = remaining.replace(cn, " ")
        # Preserve any explicit English tags written directly by planner/artist
        ascii_tokens = [t.strip() for t in re.findall(r"[A-Za-z0-9_][A-Za-z0-9_ \-]{1,40}", remaining) if t.strip()]
        tags.extend(ascii_tokens)
        if not tags:
            fallback_role = "character standing portrait, solo" if spec.category == "portrait" else "centered game item icon"
            tags.append(fallback_role)
        return tags

    def _call_llm_tags(self, spec: AssetSpec, preset: StylePreset) -> list[str] | None:
        if not self.api_key:
            return None
        sys_msg = (
            "Convert the game planner's asset description into concise English Danbooru/SDXL comma-separated visual tags. "
            "Output ONLY comma-separated tags without commentary."
        )
        user_msg = f"Category: {spec.category}\nStyle: {preset.title}\nAsset: {spec.name}\nDescription: {spec.description}"
        try:
            resp = httpx.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={
                    "model": self.model,
                    "temperature": 0.2,
                    "messages": [
                        {"role": "system", "content": sys_msg},
                        {"role": "user", "content": user_msg},
                    ],
                },
                timeout=12.0,
            )
            resp.raise_for_status()
            text = resp.json()["choices"][0]["message"]["content"].strip()
            return [t.strip() for t in text.split(",") if t.strip()]
        except Exception:
            return None

    def compile(self, spec: AssetSpec, preset: StylePreset) -> CompiledPrompt:
        active_loras = self._enrich_loras(spec, preset)
        warnings = check_lora_compatibility(preset, active_loras)
        clip_skip = resolve_clip_skip(preset)

        llm_tags = self._call_llm_tags(spec, preset)
        source = "llm" if llm_tags else "rule_fallback"
        subject_tags = llm_tags if llm_tags else self._translate_rule_based(spec)

        trigger_tags: list[str] = []
        for slot in active_loras:
            for tw in slot.trigger_words:
                if tw not in trigger_tags:
                    trigger_tags.append(tw)

        all_pos: list[str] = []
        for segment in [*trigger_tags, *subject_tags, *preset.quality_tags]:
            for sub in [s.strip() for s in segment.split(",") if s.strip()]:
                if sub.lower() not in {x.lower() for x in all_pos}:
                    all_pos.append(sub)

        pruned_neg = _prune_conflicting_negatives(all_pos, preset.negative_tags)
        return CompiledPrompt(
            positive=", ".join(all_pos),
            negative=", ".join(pruned_neg),
            clip_skip=clip_skip,
            active_loras=active_loras,
            warnings=warnings,
            compiler_source=source,  # type: ignore[arg-type]
        )
