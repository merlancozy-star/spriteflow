from __future__ import annotations

import hashlib
import io
import time
import uuid
from typing import Any, Protocol

import httpx
from PIL import Image, ImageDraw

from .models import CompiledWorkflow


class ComfyWorker(Protocol):
    def execute(self, workflow: CompiledWorkflow, seed: int) -> bytes: ...
    def free_vram(self) -> bool: ...


class ComfyHttpWorker:
    """Connects to a local ComfyUI (127.0.0.1:8188) or remote Colab tunnel endpoint."""

    def __init__(self, base_url: str = "http://127.0.0.1:8188", poll_interval: float = 0.8, timeout_sec: float = 180.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.poll_interval = poll_interval
        self.timeout_sec = timeout_sec
        self.client_id = uuid.uuid4().hex

    def health_check(self) -> dict[str, Any]:
        resp = httpx.get(f"{self.base_url}/system_stats", timeout=5.0)
        resp.raise_for_status()
        return resp.json()

    def get_node_info(self, node_name: str) -> dict[str, Any]:
        resp = httpx.get(f"{self.base_url}/object_info/{node_name}", timeout=10.0)
        resp.raise_for_status()
        return resp.json().get(node_name, {})

    def free_vram(self) -> bool:
        try:
            resp = httpx.post(
                f"{self.base_url}/free",
                json={"unload_models": True, "free_memory": True},
                timeout=15.0,
            )
            resp.raise_for_status()
            return True
        except Exception:
            return False

    def execute(self, workflow: CompiledWorkflow, seed: int) -> bytes:
        submit = httpx.post(
            f"{self.base_url}/prompt",
            json={"prompt": workflow.prompt_dag, "client_id": self.client_id},
            timeout=20.0,
        )
        submit.raise_for_status()
        prompt_id = submit.json()["prompt_id"]

        deadline = time.monotonic() + self.timeout_sec
        while time.monotonic() < deadline:
            hist_resp = httpx.get(f"{self.base_url}/history/{prompt_id}", timeout=10.0)
            hist_resp.raise_for_status()
            hist = hist_resp.json()
            if prompt_id in hist:
                outputs = hist[prompt_id].get("outputs", {})
                images = (outputs.get(workflow.output_node_id) or {}).get("images") or []
                if not images:
                    for node_out in outputs.values():
                        if node_out.get("images"):
                            images = node_out["images"]
                            break
                if not images:
                    raise RuntimeError(f"ComfyUI prompt {prompt_id} finished without output images")
                img_meta = images[0]
                view_resp = httpx.get(
                    f"{self.base_url}/view",
                    params={
                        "filename": img_meta["filename"],
                        "subfolder": img_meta.get("subfolder", ""),
                        "type": img_meta.get("type", "output"),
                    },
                    timeout=30.0,
                )
                view_resp.raise_for_status()
                return view_resp.content
            time.sleep(self.poll_interval)
        raise TimeoutError(f"ComfyUI job {prompt_id} timed out after {self.timeout_sec}s")


class LocalPreviewWorker:
    """Deterministic synthetic sprite renderer for offline dry-runs, local Web previews, and CI."""

    def __init__(self) -> None:
        self.freed_count = 0

    def free_vram(self) -> bool:
        self.freed_count += 1
        return True

    def execute(self, workflow: CompiledWorkflow, seed: int) -> bytes:
        width, height = 512, 512
        pos_text = ""
        for node in workflow.prompt_dag.values():
            ctype = node.get("class_type")
            inp = node.get("inputs", {})
            if ctype == "EmptyLatentImage":
                width = min(1024, int(inp.get("width", 512)))
                height = min(1216, int(inp.get("height", 512)))
            elif ctype == "CLIPTextEncode" and not pos_text:
                pos_text = str(inp.get("text", ""))

        digest = hashlib.sha256(f"{seed}:{pos_text}".encode("utf-8")).digest()
        bg = (236, 240, 245) if "icon" in pos_text.lower() else (28 + digest[0] % 40, 34 + digest[1] % 40, 58 + digest[2] % 55)
        fg1 = (90 + digest[3] % 140, 75 + digest[4] % 140, 130 + digest[5] % 120)
        fg2 = (180 + digest[6] % 70, 150 + digest[7] % 90, 95 + digest[8] % 130)

        im = Image.new("RGB", (width, height), bg)
        draw = ImageDraw.Draw(im)

        cx, cy = width // 2, height // 2
        r = min(width, height) // 3
        # Crisp multi-layered emblem/character silhouette away from corners so alpha flood-fill cleanly removes background
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=fg1, outline=fg2, width=6)
        draw.polygon(
            [(cx, cy - int(r * 0.85)), (cx + int(r * 0.65), cy + int(r * 0.55)), (cx - int(r * 0.65), cy + int(r * 0.55))],
            fill=fg2,
            outline=(250, 250, 252),
        )
        draw.ellipse((cx - r // 4, cy - r // 3, cx + r // 4, cy + r // 6), fill=(245, 245, 250))

        buf = io.BytesIO()
        im.save(buf, format="PNG")
        return buf.getvalue()
