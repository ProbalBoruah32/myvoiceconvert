import asyncio
import base64
import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Dict

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from app.rvc_engine import RVCStreamingEngine, StreamSession


MODELS_DIR = Path(os.environ.get("VOICE_MODELS_DIR", Path(__file__).resolve().parents[2] / "models"))
engine = RVCStreamingEngine(str(MODELS_DIR))
sessions: Dict[str, StreamSession] = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    yield
    sessions.clear()


app = FastAPI(title="VoiceMorph AI API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class LoadModelRequest(BaseModel):
    model_id: str


class StreamSettings(BaseModel):
    pitch_shift: float = 12.0
    rms_mix_rate: float = 0.25
    protect: float = 0.33
    enabled: bool = True


@app.get("/api/health")
def health():
    return {"ok": True}


@app.get("/api/status")
def status():
    return engine.get_status()


@app.get("/api/models")
def models():
    return {"models": [m.to_dict() for m in engine.registry.list_all()], "active": engine.active_model_info.to_dict() if engine.active_model_info else None}


@app.post("/api/models/load")
def load_model(payload: LoadModelRequest):
    try:
        return {"model": engine.load_model(payload.model_id).to_dict()}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/models/upload")
async def upload_model(file: UploadFile = File(...), name: str = "Custom Voice"):
    if not file.filename or not file.filename.lower().endswith(".onnx"):
        raise HTTPException(status_code=400, detail="Upload an RVC v2 .onnx file")
    with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as tmp:
        while chunk := await file.read(1024 * 1024):
            tmp.write(chunk)
        temp_path = tmp.name
    try:
        info, summary = engine.registry.register_custom_onnx(temp_path, name, file.filename)
        return {"model": info.to_dict(), "summary": summary}
    except Exception as exc:
        if os.path.exists(temp_path):
            os.unlink(temp_path)
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.websocket("/ws/convert")
async def convert_socket(ws: WebSocket):
    await ws.accept()
    session_id = id(ws).__str__()
    session = StreamSession()
    sessions[session_id] = session
    await ws.send_json({"type": "ready", "output_sr": session.output_sr})
    try:
        while True:
            message = await ws.receive()
            if "text" in message:
                import json

                payload = json.loads(message["text"])
                if payload.get("type") == "settings":
                    session.pitch_shift = float(payload.get("pitch_shift", session.pitch_shift))
                    session.rms_mix_rate = float(payload.get("rms_mix_rate", session.rms_mix_rate))
                    session.protect = float(payload.get("protect", session.protect))
                    session.enabled = bool(payload.get("enabled", session.enabled))
                elif payload.get("type") == "reset":
                    session.reset()
                elif payload.get("type") == "stop":
                    break
                continue

            if "bytes" not in message:
                continue
            pcm = np.frombuffer(message["bytes"], dtype=np.float32).copy()
            if len(pcm) == 0:
                continue
            converted, stats = engine.process_stream_chunk(session, pcm)
            if converted is not None:
                await ws.send_bytes(converted.astype(np.float32).tobytes())
                await ws.send_json({"type": "metrics", "capture_ms": round(len(pcm) / 16.0, 2), **stats})
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        try:
            await ws.send_json({"type": "error", "message": str(exc)})
        except Exception:
            pass
    finally:
        sessions.pop(session_id, None)
