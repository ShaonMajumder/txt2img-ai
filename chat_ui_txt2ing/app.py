import base64
import copy
import json
import os
import random
import sqlite3
import struct
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
import websockets
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

COMFY_HOST = os.getenv("COMFY_HOST", "127.0.0.1:8188")
COMFY_HTTP = f"http://{COMFY_HOST}"
COMFY_WS = f"ws://{COMFY_HOST}/ws"

BASE_DIR = Path(__file__).resolve().parent
WORKFLOWS_DIR = Path(os.getenv("WORKFLOWS_DIR", BASE_DIR / "workflows"))
DEFAULT_WORKFLOW_PATH = Path(
    os.getenv(
        "WORKFLOW_PATH",
        WORKFLOWS_DIR / "workflow_api_sd15_realistic_vision_v51_gpu_facedetailer.json",
    )
)
STATIC_DIR = BASE_DIR / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = Path(os.getenv("FAVORITES_DB_PATH", BASE_DIR / "favorites.db"))


class FavoriteCreate(BaseModel):
    steps: int
    cfg: float
    workflow: str
    seed: int
    positive_prompt: str
    negative_prompt: str = ""
    image_url: str = ""


def init_db() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS favorites (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                steps INTEGER NOT NULL,
                cfg REAL NOT NULL,
                workflow TEXT NOT NULL,
                seed INTEGER NOT NULL,
                positive_prompt TEXT NOT NULL,
                negative_prompt TEXT NOT NULL DEFAULT '',
                image_url TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


init_db()

app = FastAPI(title="txt2img-ai GPU Chat Studio")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def list_workflow_files() -> List[str]:
    if not WORKFLOWS_DIR.exists() or not WORKFLOWS_DIR.is_dir():
        return []
    return sorted(p.name for p in WORKFLOWS_DIR.glob("*.json") if p.is_file())


def resolve_workflow_path(workflow_name: Optional[str] = None) -> Path:
    if workflow_name:
        safe_name = Path(workflow_name).name
        if safe_name != workflow_name or not safe_name.endswith(".json"):
            raise FileNotFoundError(f"Invalid workflow filename: {workflow_name}")
        candidate = WORKFLOWS_DIR / safe_name
        if candidate.exists() and candidate.is_file():
            return candidate
        raise FileNotFoundError(f"Workflow not found in {WORKFLOWS_DIR}: {safe_name}")

    if DEFAULT_WORKFLOW_PATH.exists():
        return DEFAULT_WORKFLOW_PATH

    available = list_workflow_files()
    if available:
        return WORKFLOWS_DIR / available[0]

    raise FileNotFoundError(
        f"No workflow .json files found in {WORKFLOWS_DIR}. Export via Dev Mode -> 'Save (API Format)'."
    )


def load_workflow_template(workflow_name: Optional[str] = None) -> Dict[str, Any]:
    wf_path = resolve_workflow_path(workflow_name)
    with wf_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def resolve_seed(seed: Optional[int], randomize: bool = False) -> int:
    if randomize or seed is None or int(seed) < 0:
        return random.randint(1, 2**53 - 1)
    return int(seed)


def inject_parameters(
    workflow: Dict[str, Any],
    positive_prompt: str,
    negative_prompt: str,
    steps: Optional[int] = None,
    cfg: Optional[float] = None,
    seed: Optional[int] = None,
    randomize_seed: bool = False,
    width: Optional[int] = None,
    height: Optional[int] = None,
) -> Dict[str, Any]:
    wf = copy.deepcopy(workflow)
    final_seed = resolve_seed(seed, randomize=randomize_seed)

    ksampler_id = None
    pos_node_id = None
    neg_node_id = None

    for node_id, node in wf.items():
        if node.get("class_type") == "KSampler":
            ksampler_id = node_id
            inputs = node.get("inputs", {})
            if isinstance(inputs.get("positive"), list):
                pos_node_id = str(inputs["positive"][0])
            if isinstance(inputs.get("negative"), list):
                neg_node_id = str(inputs["negative"][0])
            break

    if not pos_node_id and "2" in wf:
        pos_node_id = "2"
    if not neg_node_id and "3" in wf:
        neg_node_id = "3"

    if pos_node_id and pos_node_id in wf:
        wf[pos_node_id]["inputs"]["text"] = positive_prompt

    if neg_node_id and neg_node_id in wf:
        wf[neg_node_id]["inputs"]["text"] = negative_prompt

    if ksampler_id:
        ks_inputs = wf[ksampler_id]["inputs"]
        ks_inputs["seed"] = final_seed
        if steps is not None:
            ks_inputs["steps"] = int(steps)
        if cfg is not None:
            ks_inputs["cfg"] = float(cfg)

    for node in wf.values():
        if node.get("class_type") == "FaceDetailer":
            fd_inputs = node.get("inputs", {})
            if "seed" in fd_inputs:
                fd_inputs["seed"] = final_seed

    if width or height:
        for node in wf.values():
            if node.get("class_type") == "EmptyLatentImage":
                if width:
                    node["inputs"]["width"] = int(width)
                if height:
                    node["inputs"]["height"] = int(height)

    return wf


def parse_comfy_binary_preview(raw_bytes: bytes) -> Optional[str]:
    """
    ComfyUI binary WebSocket frame format:
      bytes 0..4 : uint32 big-endian event_type (1 = PREVIEW_IMAGE)
      bytes 4..8 : uint32 big-endian image_format (1 = JPEG, 2 = PNG)
      bytes 8..  : encoded image bytes
    """
    if len(raw_bytes) <= 8:
        return None
    event_type, image_format = struct.unpack(">II", raw_bytes[:8])
    if event_type != 1:
        return None
    mime = "image/png" if image_format == 2 else "image/jpeg"
    b64 = base64.b64encode(raw_bytes[8:]).decode("ascii")
    return f"data:{mime};base64,{b64}"


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/workflows")
async def get_workflows() -> Dict[str, Any]:
    workflows = list_workflow_files()
    default_wf = ""
    try:
        resolved = resolve_workflow_path()
        if resolved.parent == WORKFLOWS_DIR:
            default_wf = resolved.name
    except FileNotFoundError:
        default_wf = workflows[0] if workflows else ""

    return {
        "workflows_dir": str(WORKFLOWS_DIR),
        "workflows": workflows,
        "default": default_wf,
    }


@app.get("/api/favorites")
async def list_favorites() -> Dict[str, Any]:
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT id, steps, cfg, workflow, seed, positive_prompt, negative_prompt, image_url, created_at
            FROM favorites
            ORDER BY id DESC
            """
        ).fetchall()
    return {"favorites": [dict(row) for row in rows]}


@app.post("/api/favorites")
async def create_favorite(item: FavoriteCreate) -> Dict[str, Any]:
    created_at = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.execute(
            """
            INSERT INTO favorites (steps, cfg, workflow, seed, positive_prompt, negative_prompt, image_url, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                int(item.steps),
                float(item.cfg),
                item.workflow,
                int(item.seed),
                item.positive_prompt,
                item.negative_prompt,
                item.image_url,
                created_at,
            ),
        )
        conn.commit()
        fav_id = cursor.lastrowid

    return {
        "favorite": {
            "id": fav_id,
            "steps": int(item.steps),
            "cfg": float(item.cfg),
            "workflow": item.workflow,
            "seed": int(item.seed),
            "positive_prompt": item.positive_prompt,
            "negative_prompt": item.negative_prompt,
            "image_url": item.image_url,
            "created_at": created_at,
        }
    }


@app.delete("/api/favorites/{favorite_id}")
async def delete_favorite(favorite_id: int) -> Dict[str, Any]:
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.execute("DELETE FROM favorites WHERE id = ?", (favorite_id,))
        conn.commit()
        if cursor.rowcount == 0:
            raise HTTPException(status_code=404, detail="Favorite not found")
    return {"deleted": favorite_id}


@app.get("/api/health")
async def health() -> Dict[str, Any]:
    workflows = list_workflow_files()
    workflow_ok = len(workflows) > 0 or DEFAULT_WORKFLOW_PATH.exists()
    active_wf = ""
    try:
        active_wf = str(resolve_workflow_path())
    except FileNotFoundError:
        active_wf = str(DEFAULT_WORKFLOW_PATH)

    comfy_ok = False
    devices = []
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            r = await client.get(f"{COMFY_HTTP}/system_stats")
            if r.status_code == 200:
                comfy_ok = True
                devices = r.json().get("devices", [])
    except Exception:
        pass

    return {
        "comfy_host": COMFY_HOST,
        "comfy_connected": comfy_ok,
        "workflow_found": workflow_ok,
        "workflow_path": active_wf,
        "workflows_dir": str(WORKFLOWS_DIR),
        "workflows": workflows,
        "db_path": str(DB_PATH),
        "devices": devices,
    }


@app.get("/api/image")
async def proxy_image(
    filename: str = Query(...),
    subfolder: str = Query(""),
    folder_type: str = Query("output", alias="type"),
) -> Response:
    params = {"filename": filename, "subfolder": subfolder, "type": folder_type}
    async with httpx.AsyncClient(timeout=30.0) as client:
        r = await client.get(f"{COMFY_HTTP}/view", params=params)
        if r.status_code != 200:
            raise HTTPException(status_code=r.status_code, detail="Failed to fetch image from ComfyUI")
        return Response(content=r.content, media_type=r.headers.get("content-type", "image/png"))


@app.websocket("/ws/generate")
async def ws_generate(ws: WebSocket) -> None:
    await ws.accept()
    try:
        while True:
            payload = await ws.receive_json()
            positive = (payload.get("positive") or "").strip()
            negative = (payload.get("negative") or "").strip()
            workflow_name = (payload.get("workflow") or "").strip() or None
            steps = int(payload.get("steps", 20))
            cfg = float(payload.get("cfg", 5.5))
            randomize_seed = bool(payload.get("randomize_seed", False))
            raw_seed = payload.get("seed", -1)
            seed = -1 if raw_seed in (None, "") else int(raw_seed)
            width = int(payload.get("width", 512))
            height = int(payload.get("height", 512))

            if not positive:
                await ws.send_json({"type": "error", "message": "Positive prompt is required."})
                continue

            try:
                template = load_workflow_template(workflow_name)
                used_workflow_name = resolve_workflow_path(workflow_name).name
            except FileNotFoundError as exc:
                await ws.send_json({"type": "error", "message": str(exc)})
                continue

            workflow = inject_parameters(
                template,
                positive_prompt=positive,
                negative_prompt=negative,
                steps=steps,
                cfg=cfg,
                seed=seed,
                randomize_seed=randomize_seed,
                width=width,
                height=height,
            )

            used_seed = next(
                (n["inputs"]["seed"] for n in workflow.values() if n.get("class_type") == "KSampler"),
                seed,
            )

            client_id = str(uuid.uuid4())
            await ws.send_json(
                {
                    "type": "status",
                    "message": f"Queued [{used_workflow_name}] on ComfyUI ({COMFY_HOST}) • Seed {used_seed}",
                }
            )

            try:
                async with websockets.connect(
                    f"{COMFY_WS}?clientId={client_id}",
                    max_size=16 * 1024 * 1024,
                ) as comfy_socket:
                    async with httpx.AsyncClient(timeout=30.0) as client:
                        resp = await client.post(
                            f"{COMFY_HTTP}/prompt",
                            json={"prompt": workflow, "client_id": client_id},
                        )
                        if resp.status_code != 200:
                            await ws.send_json(
                                {
                                    "type": "error",
                                    "message": f"ComfyUI rejected workflow ({resp.status_code}): {resp.text}",
                                }
                            )
                            continue
                        prompt_id = resp.json()["prompt_id"]

                    await ws.send_json(
                        {
                            "type": "status",
                            "message": f"Running [{used_workflow_name}] • streaming latent denoising steps...",
                        }
                    )

                    completed_ok = False
                    while True:
                        msg = await comfy_socket.recv()

                        if isinstance(msg, bytes):
                            preview_uri = parse_comfy_binary_preview(msg)
                            if preview_uri:
                                await ws.send_json({"type": "preview", "image": preview_uri})
                            continue

                        data = json.loads(msg)
                        msg_type = data.get("type")
                        msg_data = data.get("data", {})

                        if msg_type == "progress" and msg_data.get("prompt_id") == prompt_id:
                            value = msg_data.get("value", 0)
                            maximum = msg_data.get("max", 1)
                            await ws.send_json(
                                {
                                    "type": "progress",
                                    "step": value,
                                    "max": maximum,
                                    "message": f"Denoising step {value}/{maximum}",
                                }
                            )

                        elif msg_type == "executing" and msg_data.get("prompt_id") == prompt_id:
                            node_id = msg_data.get("node")
                            if node_id is None:
                                completed_ok = True
                                break
                            node_class = workflow.get(str(node_id), {}).get("class_type", "")
                            if node_class == "VAEDecode":
                                await ws.send_json(
                                    {
                                        "type": "status",
                                        "message": "VAE Decode: converting final latent to image...",
                                    }
                                )

                        elif msg_type == "execution_error" and msg_data.get("prompt_id") == prompt_id:
                            await ws.send_json(
                                {
                                    "type": "error",
                                    "message": f"ComfyUI error: {msg_data.get('exception_message', 'Execution failed')}",
                                }
                            )
                            break

                    if not completed_ok:
                        continue

                    async with httpx.AsyncClient(timeout=30.0) as client:
                        hist_resp = await client.get(f"{COMFY_HTTP}/history/{prompt_id}")
                        hist_data = hist_resp.json().get(prompt_id, {})

                    final_images = []
                    for node_output in hist_data.get("outputs", {}).values():
                        for img in node_output.get("images", []):
                            url = (
                                f"/api/image?filename={img['filename']}"
                                f"&subfolder={img.get('subfolder', '')}"
                                f"&type={img.get('type', 'output')}"
                            )
                            final_images.append({"url": url, "filename": img["filename"]})

                    if final_images:
                        await ws.send_json(
                            {
                                "type": "complete",
                                "images": final_images,
                                "seed": used_seed,
                                "workflow": used_workflow_name,
                                "message": f"Finished [{used_workflow_name}] • {steps} steps • CFG {cfg} • Seed {used_seed}",
                            }
                        )
                    else:
                        await ws.send_json(
                            {
                                "type": "error",
                                "message": "Completed, but no output image was found in SaveImage outputs.",
                            }
                        )

            except Exception as exc:
                await ws.send_json({"type": "error", "message": f"Connection error: {exc}"})

    except WebSocketDisconnect:
        pass