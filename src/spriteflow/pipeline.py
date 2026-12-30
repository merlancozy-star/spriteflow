from __future__ import annotations

import base64
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from .graph_builder import compile_asset_workflow, expand_xyz_grid
from .models import AssetSpec, JobRecord, StylePreset
from .postprocess import export_game_asset_slices, inspect_image_quality
from .prompt_compiler import PromptCompiler, load_asset_specs, load_style_bundle
from .store import JobStore
from .worker import ComfyWorker, LocalPreviewWorker

SEED_RETRY_STRIDE = 10007


class BatchPipeline:
    """End-to-end batch orchestrator: spec compile -> queue -> ComfyUI DAG -> Auto-QA retry -> multi-spec slicing."""

    def __init__(
        self,
        presets_path: str | Path,
        db_path: str | Path,
        out_dir: str | Path,
        worker: ComfyWorker | None = None,
        compiler: PromptCompiler | None = None,
    ) -> None:
        self.presets, self.lora_registry = load_style_bundle(presets_path)
        self.store = JobStore(db_path)
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.worker: ComfyWorker = worker or LocalPreviewWorker()
        self.compiler = compiler or PromptCompiler(lora_registry=self.lora_registry)

    def submit_specs(self, specs: list[AssetSpec], batch_id: str = "batch_default", max_retries: int = 2) -> list[JobRecord]:
        records: list[JobRecord] = []
        for spec in specs:
            if spec.preset not in self.presets:
                raise KeyError(f"Unknown style preset '{spec.preset}'")
            preset = self.presets[spec.preset]
            s_hash = spec.spec_hash(preset)
            rec, _ = self.store.enqueue(
                batch_id=batch_id,
                asset_id=spec.asset_id,
                spec_hash=s_hash,
                spec_payload=spec.model_dump(),
                max_retries=max_retries,
            )
            records.append(rec)
        return records

    def submit_file(self, spec_file: str | Path, batch_id: str = "batch_default", max_retries: int = 2) -> list[JobRecord]:
        specs = load_asset_specs(spec_file, self.lora_registry)
        return self.submit_specs(specs, batch_id=batch_id, max_retries=max_retries)

    def _process_single_job(self, job_id: str, enable_refine: bool = True) -> JobRecord:
        loaded = self.store.get_job(job_id)
        if loaded is None:
            raise KeyError(f"Job {job_id} not found")
        record, spec_dict = loaded
        if record.status == "SUCCEEDED":
            return record

        spec = AssetSpec(**spec_dict)
        preset = self.presets[spec.preset]
        compiled_prompt = self.compiler.compile(spec, preset)

        last_reason = "unstarted"
        total_allowed = 1 + record.max_retries
        last_arch_ckpt = preset.checkpoint

        for attempt_idx in range(1, total_allowed + 1):
            try_seed = spec.seed + (attempt_idx - 1) * SEED_RETRY_STRIDE
            self.store.mark_running(job_id, attempt_idx, compiled_prompt.warnings)
            wf = compile_asset_workflow(
                spec=spec,
                preset=preset,
                compiled_prompt=compiled_prompt,
                seed=try_seed,
                enable_refine=enable_refine,
            )
            try:
                img_bytes = self.worker.execute(wf, seed=try_seed)
            except Exception as exc:
                last_reason = f"worker_error:{type(exc).__name__}"
                self.worker.free_vram()
                self.store.record_attempt(job_id, attempt_idx, try_seed, False, last_reason)
                if attempt_idx < total_allowed:
                    self.store.mark_qa_retry(job_id, attempt_idx, last_reason)
                continue

            qa = inspect_image_quality(img_bytes)
            self.store.record_attempt(job_id, attempt_idx, try_seed, qa.passed, qa.reason)
            if not qa.passed:
                last_reason = qa.reason
                if attempt_idx < total_allowed:
                    self.store.mark_qa_retry(job_id, attempt_idx, qa.reason)
                continue

            use_cutout = preset.cutout_alpha if spec.cutout_alpha is None else spec.cutout_alpha
            recipe_meta = {
                "asset_id": spec.asset_id,
                "name": spec.name,
                "category": spec.category,
                "preset": preset.key,
                "checkpoint": last_arch_ckpt,
                "seed": try_seed,
                "initial_seed": spec.seed,
                "attempts": attempt_idx,
                "steps": preset.steps,
                "cfg": preset.cfg,
                "sampler_name": preset.sampler_name,
                "scheduler": preset.scheduler,
                "clip_skip": compiled_prompt.clip_skip,
                "positive": compiled_prompt.positive,
                "negative": compiled_prompt.negative,
                "loras": [slot.model_dump() for slot in compiled_prompt.active_loras],
                "stages": wf.stage_summary,
                "cutout_alpha": use_cutout,
                "warnings": compiled_prompt.warnings,
                "qa": qa.model_dump(),
            }
            slices = export_game_asset_slices(
                img_bytes=img_bytes,
                out_dir=self.out_dir,
                asset_id=spec.asset_id,
                category=spec.category,
                cutout_alpha=use_cutout,
                recipe_metadata=recipe_meta,
                prompt_dag=wf.prompt_dag,
                canvas_workflow=wf.canvas_workflow,
            )
            return self.store.mark_finished(
                job_id=job_id,
                succeeded=True,
                attempts=attempt_idx,
                final_seed=try_seed,
                qa_reason="ok",
                outputs=slices.model_dump(),
            )

        return self.store.mark_finished(
            job_id=job_id,
            succeeded=False,
            attempts=total_allowed,
            final_seed=spec.seed + (total_allowed - 1) * SEED_RETRY_STRIDE,
            qa_reason=last_reason,
            outputs={},
        )

    def run_batch(
        self,
        batch_id: str = "batch_default",
        concurrency: int = 2,
        enable_refine: bool = True,
    ) -> dict[str, Any]:
        recovered = self.store.recover_interrupted_jobs(batch_id=batch_id)
        pending = [j for j in self.store.list_jobs(batch_id) if j.status != "SUCCEEDED"]

        last_ckpt = None
        for j in pending:
            loaded = self.store.get_job(j.job_id)
            if loaded:
                ckpt = self.presets[loaded[1]["preset"]].checkpoint
                if last_ckpt and ckpt != last_ckpt:
                    # Release ComfyUI cached model VRAM before switching base checkpoints
                    self.worker.free_vram()
                last_ckpt = ckpt

        if concurrency <= 1:
            for j in pending:
                self._process_single_job(j.job_id, enable_refine=enable_refine)
        else:
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                list(pool.map(lambda item: self._process_single_job(item.job_id, enable_refine), pending))

        all_jobs = self.store.list_jobs(batch_id)
        manifest = {
            "batch_id": batch_id,
            "recovered_from_checkpoint": recovered,
            "total": len(all_jobs),
            "succeeded": sum(1 for j in all_jobs if j.status == "SUCCEEDED"),
            "failed": sum(1 for j in all_jobs if j.status == "FAILED"),
            "assets": [j.model_dump() for j in all_jobs],
        }
        manifest_path = self.out_dir / f"{batch_id}_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        report_path = self._write_html_report(batch_id, all_jobs)
        zip_path = self.export_zip_bundle(batch_id, all_jobs)
        manifest["manifest_path"] = str(manifest_path)
        manifest["html_report"] = str(report_path)
        manifest["zip_bundle"] = str(zip_path)
        return manifest

    def run_xyz_evaluation(
        self,
        spec: AssetSpec,
        x_axis: str,
        x_values: list[str],
        y_axis: str,
        y_values: list[str],
        fixed_seed: int = 123456,
    ) -> dict[str, Any]:
        preset = self.presets[spec.preset]
        base_prompt = self.compiler.compile(spec, preset)
        cells = expand_xyz_grid(preset, base_prompt, x_axis, x_values, y_axis, y_values, fixed_seed=fixed_seed)

        xyz_dir = self.out_dir / f"xyz_{spec.asset_id}"
        xyz_dir.mkdir(parents=True, exist_ok=True)
        entries: list[dict[str, Any]] = []
        for idx, (label, cell_preset, cell_prompt, cell_seed) in enumerate(cells, 1):
            wf = compile_asset_workflow(spec, cell_preset, cell_prompt, seed=cell_seed, enable_refine=False)
            img_bytes = self.worker.execute(wf, seed=cell_seed)
            qa = inspect_image_quality(img_bytes)
            cell_png = xyz_dir / f"cell_{idx:02d}_{x_axis}_{label[x_axis]}_{y_axis}_{label[y_axis]}.png"
            cell_png.write_bytes(img_bytes)
            entries.append({"index": idx, "axes": label, "png": str(cell_png), "qa": qa.model_dump()})

        summary = {
            "asset_id": spec.asset_id,
            "x_axis": x_axis,
            "x_values": x_values,
            "y_axis": y_axis,
            "y_values": y_values,
            "fixed_seed": fixed_seed,
            "cells": entries,
        }
        grid_json = xyz_dir / "xyz_summary.json"
        grid_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        summary["summary_json"] = str(grid_json)
        return summary

    def export_zip_bundle(self, batch_id: str, jobs: list[JobRecord]) -> Path:
        zip_path = self.out_dir / f"{batch_id}_bundle.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            manifest_file = self.out_dir / f"{batch_id}_manifest.json"
            if manifest_file.exists():
                zf.write(manifest_file, arcname=manifest_file.name)
            for j in jobs:
                if j.status != "SUCCEEDED":
                    continue
                for key in ("master_png", "bust_512_png", "icon_128_png", "workflow_json", "sidecar_json"):
                    fpath = j.outputs.get(key)
                    if fpath and Path(fpath).exists():
                        p = Path(fpath)
                        zf.write(p, arcname=f"{j.asset_id}/{p.name}")
        return zip_path

    def _write_html_report(self, batch_id: str, jobs: list[JobRecord]) -> Path:
        cards: list[str] = []
        for j in jobs:
            icon_p = j.outputs.get("icon_128_png")
            thumb_html = ""
            if icon_p and Path(icon_p).exists():
                b64 = base64.b64encode(Path(icon_p).read_bytes()).decode("ascii")
                thumb_html = f'<img src="data:image/png;base64,{b64}" width="96" height="96" style="border-radius:6px;background:#e2e8f0;" />'
            warn_str = "; ".join(j.warnings) if j.warnings else "none"
            cards.append(
                f"""
                <tr>
                  <td>{thumb_html}</td>
                  <td><strong>{j.asset_id}</strong><br/><small>{j.job_id}</small></td>
                  <td>{j.status}</td>
                  <td>{j.attempts} (seed={j.final_seed})</td>
                  <td>{j.qa_reason}</td>
                  <td><small>{warn_str}</small></td>
                </tr>
                """
            )
        html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head><meta charset="utf-8"><title>SpriteFlow Batch Report - {batch_id}</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 24px; color: #0f172a; }}
table {{ border-collapse: collapse; width: 100%; margin-top: 16px; }}
th, td {{ border: 1px solid #cbd5e1; padding: 10px; text-align: left; vertical-align: middle; }}
th {{ background: #f1f5f9; }}
</style></head>
<body>
<h2>SpriteFlow 批量美术资产质检与切图报告（{batch_id}）</h2>
<p>总任务：{len(jobs)} ｜ 成功：{sum(1 for x in jobs if x.status == 'SUCCEEDED')} ｜ 失败：{sum(1 for x in jobs if x.status == 'FAILED')}</p>
<table>
  <thead><tr><th>128×128 Icon 预览</th><th>资产 ID</th><th>状态</th><th>尝试次数与最终种子</th><th>质检结果</th><th>兼容检查</th></tr></thead>
  <tbody>{''.join(cards)}</tbody>
</table>
</body></html>"""
        report_path = self.out_dir / f"{batch_id}_report.html"
        report_path.write_text(html, encoding="utf-8")
        return report_path
