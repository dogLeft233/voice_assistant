# FastAPI Application
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pathlib import Path
import uvicorn

app = FastAPI(title="Voice Assistant API", version="0.1.0")

# CORS 配置
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 静态文件
static_dir = Path(__file__).parent / "static"
static_dir.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


@app.get("/health")
async def health_check():
    """健康检查"""
    return {"status": "ok", "service": "voice-assistant-api"}


@app.get("/")
async def root():
    """API 根路径"""
    return {
        "message": "Voice Assistant API",
        "docs": "/docs",
        "version": "0.1.0"
    }


# 导入路由
from . import audio as audio_api
app.include_router(audio_api.router, prefix="/api", tags=["Audio"])


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)