from __future__ import annotations

from pathlib import Path
from fastapi.testclient import TestClient

from spriteflow.pipeline import BatchPipeline, SEED_RETRY_STRIDE
from spriteflow.server import create_app
from tests.fixtures.faulty_worker import FlakyBlackFrameWorker


def test_batch_pipeline_auto_qa_retry_idempotency_and_checkpoint_resume(tmp_path: Path):
    flaky = FlakyBlackFrameWorker(fail_first_n=1)
    pipe = BatchPipeline(
        presets_path="presets/game_styles.yaml",
        db_path=tmp_path / "queue.db",
        out_dir=tmp_path / "out",
        worker=flaky,
    )

    first_submit = pipe.submit_file("examples/mmo_assets_batch.csv", batch_id="b1", max_retries=2)
    # Submitting identical CSV again must deduplicate by spec_hash without creating duplicate jobs
    second_submit = pipe.submit_file("examples/mmo_assets_batch.csv", batch_id="b1", max_retries=2)
    assert [r.job_id for r in first_submit] == [r.job_id for r in second_submit]

    # Simulate an interrupted mid-flight RUNNING job before batch execution
    pipe.store.mark_running(first_submit[0].job_id, 1, [])

    summary = pipe.run_batch(batch_id="b1", concurrency=2)
    assert summary["recovered_from_checkpoint"] == 1
    assert summary["total"] == 4
    assert summary["succeeded"] == 4
    assert summary["failed"] == 0
    assert Path(summary["html_report"]).exists()
    assert Path(summary["zip_bundle"]).exists()

    for job_meta in summary["assets"]:
        # Attempt 1 injected a black frame -> Auto-QA caught it and shifted seed on Attempt 2
        assert job_meta["attempts"] == 2
        assert (job_meta["final_seed"] - first_submit[0].final_seed) % 1 == 0
    first_job = summary["assets"][0]
    assert first_job["final_seed"] == 102401 + SEED_RETRY_STRIDE


def test_fastapi_workbench_endpoints(tmp_path: Path):
    app = create_app(
        presets_path="presets/game_styles.yaml",
        db_path=tmp_path / "web.db",
        out_dir=tmp_path / "web_out",
    )
    client = TestClient(app)

    home = client.get("/")
    assert home.status_code == 200
    assert "SpriteFlow" in home.text

    csv_body = (
        "asset_id,category,name,preset,description,seed,loras,cutout_alpha\n"
        "icon_ring,icon,星辉戒,dark_arpg_icon,银质炼金封口，独立道具图标,3001,rpg_icon_sdxl.safetensors:0.8,true\n"
    )
    res = client.post("/api/batches", json={"batch_id": "api_b1", "csv_or_yaml": csv_body, "concurrency": 1})
    assert res.status_code == 200
    data = res.json()
    assert data["succeeded"] == 1
    master_png = data["assets"][0]["outputs"]["master_png"]

    insp = client.post("/api/inspect-png", json={"png_path": master_png})
    assert insp.status_code == 200
    assert insp.json()["seed"] == 3001
