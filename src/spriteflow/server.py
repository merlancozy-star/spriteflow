from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .models import AssetSpec
from .pipeline import BatchPipeline
from .postprocess import extract_png_recipe
from .prompt_compiler import load_asset_specs
from .worker import ComfyHttpWorker, LocalPreviewWorker


class BatchSubmitRequest(BaseModel):
    batch_id: str = "batch_web"
    csv_or_yaml: str
    concurrency: int = 2
    enable_refine: bool = True
    max_retries: int = 2


class XYZRequest(BaseModel):
    spec: AssetSpec
    x_axis: str = "cfg"
    x_values: list[str] = Field(default_factory=lambda: ["4.5", "5.5", "6.5"])
    y_axis: str = "sampler"
    y_values: list[str] = Field(default_factory=lambda: ["euler", "euler_ancestral"])
    fixed_seed: int = 123456


class InspectPngRequest(BaseModel):
    png_path: str


def create_app(
    presets_path: str | Path = "presets/game_styles.yaml",
    db_path: str | Path = "outputs/spriteflow.db",
    out_dir: str | Path = "outputs/assets",
    comfy_url: str | None = None,
) -> FastAPI:
    worker = ComfyHttpWorker(comfy_url) if comfy_url else LocalPreviewWorker()
    pipeline = BatchPipeline(presets_path=presets_path, db_path=db_path, out_dir=out_dir, worker=worker)

    app = FastAPI(title="SpriteFlow Workbench", version="0.2.0")
    app.state.pipeline = pipeline

    @app.get("/", response_class=HTMLResponse)
    def workbench_home() -> str:
        preset_opts = "".join(f"<li><code>{k}</code> — {v.title} ({v.checkpoint})</li>" for k, v in pipeline.presets.items())
        return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head><meta charset="utf-8"><title>SpriteFlow 游戏美术批处理工作台</title>
<style>
body {{ font-family: system-ui, "Microsoft YaHei", sans-serif; max-width: 960px; margin: 28px auto; padding: 0 16px; color: #1e293b; }}
textarea {{ width: 100%; height: 140px; font-family: Consolas, monospace; padding: 8px; }}
button {{ background: #1b365d; color: #fff; border: 0; padding: 8px 16px; border-radius: 4px; cursor: pointer; margin-top: 8px; }}
pre {{ background: #f8fafc; border: 1px solid #e2e8f0; padding: 12px; overflow-x: auto; }}
</style></head>
<body>
  <h2>SpriteFlow · 游戏美术资产批处理与质检工作台</h2>
  <p>已加载项目预设：</p><ul>{preset_opts}</ul>
  <h3>提交策划 CSV / YAML 批量设定表</h3>
  <textarea id="specBox">asset_id,category,name,preset,description,seed,loras,cutout_alpha
npc_frost_mage,portrait,银霜司祭·艾琳,mmo_cel_portrait,银色齐肩发，紫瞳，冰晶法杖立绘,102401,cel_lineart_xl.safetensors:0.75,false
item_crimson_dagger,icon,猩红撕裂短匕,dark_arpg_icon,暗金锯齿短剑，暗红微光，独立道具图标,204801,rpg_icon_sdxl.safetensors:0.85,true</textarea>
  <br/><button onclick="runBatch()">编译 DAG 并批量生成切图</button>
  <pre id="out">等待提交任务...</pre>
  <script>
    async function runBatch() {{
      document.getElementById('out').textContent = '正在执行...';
      const r = await fetch('/api/batches', {{
        method: 'POST',
        headers: {{'Content-Type': 'application/json'}},
        body: JSON.stringify({{batch_id: 'web_run', csv_or_yaml: document.getElementById('specBox').value}})
      }});
      document.getElementById('out').textContent = JSON.stringify(await r.json(), null, 2);
    }}
  </script>
</body></html>"""

    @app.get("/api/presets")
    def get_presets() -> dict[str, Any]:
        return {k: v.model_dump() for k, v in pipeline.presets.items()}

    @app.post("/api/batches")
    def create_and_run_batch(req: BatchSubmitRequest) -> dict[str, Any]:
        try:
            specs = load_asset_specs(req.csv_or_yaml, pipeline.lora_registry)
            pipeline.submit_specs(specs, batch_id=req.batch_id, max_retries=req.max_retries)
            return pipeline.run_batch(batch_id=req.batch_id, concurrency=req.concurrency, enable_refine=req.enable_refine)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/jobs")
    def list_jobs(batch_id: str | None = None) -> list[dict[str, Any]]:
        return [j.model_dump() for j in pipeline.store.list_jobs(batch_id=batch_id)]

    @app.post("/api/xyz-grid")
    def run_xyz(req: XYZRequest) -> dict[str, Any]:
        try:
            return pipeline.run_xyz_evaluation(
                spec=req.spec,
                x_axis=req.x_axis,
                x_values=req.x_values,
                y_axis=req.y_axis,
                y_values=req.y_values,
                fixed_seed=req.fixed_seed,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/inspect-png")
    def inspect_png(req: InspectPngRequest) -> dict[str, Any]:
        p = Path(req.png_path)
        if not p.exists():
            raise HTTPException(status_code=404, detail=f"File not found: {req.png_path}")
        try:
            return extract_png_recipe(p)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    return app
