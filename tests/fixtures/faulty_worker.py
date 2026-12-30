from __future__ import annotations

import io
from PIL import Image

from spriteflow.models import CompiledWorkflow
from spriteflow.worker import LocalPreviewWorker


class FlakyBlackFrameWorker:
    """Injects an all-black corrupted frame on the first attempt of a target asset to test Auto-QA seed-shift retry."""

    def __init__(self, fail_first_n: int = 1) -> None:
        self.fail_first_n = fail_first_n
        self.calls_per_output: dict[str, int] = {}
        self.healthy = LocalPreviewWorker()
        self.freed_count = 0

    def free_vram(self) -> bool:
        self.freed_count += 1
        return True

    def execute(self, workflow: CompiledWorkflow, seed: int) -> bytes:
        save_prefix = workflow.prompt_dag[workflow.output_node_id]["inputs"].get("filename_prefix", "default")
        count = self.calls_per_output.get(save_prefix, 0) + 1
        self.calls_per_output[save_prefix] = count

        if count <= self.fail_first_n:
            black = Image.new("RGB", (256, 256), (1, 1, 1))
            buf = io.BytesIO()
            black.save(buf, format="PNG")
            return buf.getvalue()

        return self.healthy.execute(workflow, seed=seed)
