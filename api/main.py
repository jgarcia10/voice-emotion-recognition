import os
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware

from api.analysis import NoVoiceError, analyse
from api.decode import DecodeError, decode
from api.registry import Registry

MAX_BYTES = 10 * 1024 * 1024
MAX_MODELS = 8


def create_app() -> FastAPI:
    app = FastAPI(title="Voice Emotion Recognition API")
    registry = Registry(Path(os.environ.get("SER_WEIGHTS_DIR", "api/weights")))
    origins = [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "").split(",") if o.strip()]
    app.add_middleware(CORSMiddleware, allow_origins=origins + ["http://localhost:5173"],
                       allow_methods=["GET", "POST"], allow_headers=["*"])

    @app.get("/health")
    def health():
        return {"status": "ok", "models": len(registry.index)}

    @app.get("/models")
    def models():
        return {"models": registry.index}

    @app.post("/predict")
    async def predict(audio: UploadFile = File(...), models: list[str] = Form(default=[])):
        if not models:
            raise HTTPException(422, "select at least one model")
        if len(models) > MAX_MODELS:
            raise HTTPException(422, f"select at most {MAX_MODELS} models")
        data = await audio.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise HTTPException(413, "audio file is larger than 10 MB")
        for m in models:
            try:
                registry.get(m)
            except KeyError:
                raise HTTPException(404, f"unknown model: {m}")
        try:
            y = await run_in_threadpool(decode, data)
            return await run_in_threadpool(analyse, y, registry, models)
        except (DecodeError, NoVoiceError) as exc:
            raise HTTPException(422, str(exc))

    return app


app = create_app() if os.environ.get("SER_EAGER_APP", "1") == "1" and Path(
    os.environ.get("SER_WEIGHTS_DIR", "api/weights"), "index.json").exists() else None
