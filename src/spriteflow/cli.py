from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import uvicorn

from .models import AssetSpec
from .pipeline import BatchPipeline
from .postprocess import extract_png_recipe
from .server import create_app
from .worker import ComfyHttpWorker, LocalPreviewWorker


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="spriteflow", description="SpriteFlow ComfyUI Game Asset Batch Workbench")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_demo = sub.add_parser("demo", help="Run offline end-to-end batch + XYZ demo using sample MMO asset sheet")
    p_demo.add_argument("--presets", default="presets/game_styles.yaml")
    p_demo.add_argument("--input", default="examples/mmo_assets_batch.csv")
    p_demo.add_argument("--out-dir", default="outputs/demo_run")

    p_batch = sub.add_parser("batch", help="Compile and execute an asset CSV/YAML batch against ComfyUI or preview worker")
    p_batch.add_argument("--input", required=True, help="Path to CSV or YAML asset spec sheet")
    p_batch.add_argument("--presets", default="presets/game_styles.yaml")
    p_batch.add_argument("--batch-id", default="batch_cli")
    p_batch.add_argument("--out-dir", default="outputs/batch_cli")
    p_batch.add_argument("--comfy-url", default="", help="ComfyUI local/Colab URL, e.g. http://127.0.0.1:8188")
    p_batch.add_argument("--concurrency", type=int, default=2)

    p_insp = sub.add_parser("inspect-png", help="Reverse-parse recipe and ComfyUI sampling metadata from an exported PNG")
    p_insp.add_argument("png", help="Path to PNG image")

    p_srv = sub.add_parser("serve", help="Start FastAPI Web Workbench")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8090)
    p_srv.add_argument("--presets", default="presets/game_styles.yaml")
    p_srv.add_argument("--out-dir", default="outputs/web")
    p_srv.add_argument("--comfy-url", default="")

    args = parser.parse_args(argv)

    if args.cmd == "demo":
        out = Path(args.out_dir)
        pipe = BatchPipeline(
            presets_path=args.presets,
            db_path=out / "spriteflow.db",
            out_dir=out,
            worker=LocalPreviewWorker(),
        )
        pipe.submit_file(args.input, batch_id="mmo_demo")
        result = pipe.run_batch(batch_id="mmo_demo", concurrency=2)
        xyz = pipe.run_xyz_evaluation(
            spec=AssetSpec(
                asset_id="npc_frost_mage",
                category="portrait",
                name="银霜司祭·艾琳",
                preset="mmo_cel_portrait",
                description="银色齐肩发，紫瞳，冰晶法杖立绘",
            ),
            x_axis="cfg",
            x_values=["4.5", "5.5", "6.5"],
            y_axis="sampler",
            y_values=["euler", "euler_ancestral"],
            fixed_seed=102401,
        )
        print(
            json.dumps(
                {
                    "batch": {k: result[k] for k in ("batch_id", "total", "succeeded", "failed", "manifest_path", "html_report", "zip_bundle")},
                    "xyz_cells": len(xyz["cells"]),
                    "xyz_summary": xyz["summary_json"],
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0 if result["failed"] == 0 else 1

    if args.cmd == "batch":
        out = Path(args.out_dir)
        worker = ComfyHttpWorker(args.comfy_url) if args.comfy_url else LocalPreviewWorker()
        pipe = BatchPipeline(presets_path=args.presets, db_path=out / "spriteflow.db", out_dir=out, worker=worker)
        pipe.submit_file(args.input, batch_id=args.batch_id)
        result = pipe.run_batch(batch_id=args.batch_id, concurrency=args.concurrency)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0 if result["failed"] == 0 else 1

    if args.cmd == "inspect-png":
        recipe = extract_png_recipe(args.png)
        print(json.dumps(recipe, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "serve":
        app = create_app(
            presets_path=args.presets,
            db_path=Path(args.out_dir) / "spriteflow.db",
            out_dir=args.out_dir,
            comfy_url=args.comfy_url or None,
        )
        uvicorn.run(app, host=args.host, port=args.port)
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
