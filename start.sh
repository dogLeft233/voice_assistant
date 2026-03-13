#!/bin/bash
# 一键启动语音助手（后端 + 前端）

cd "$(dirname "$0")"

echo "🚀 启动语音助手..."

# 启动后端 API (后台运行，保留日志到文件)
echo "📡 启动后端 API 服务..."
LOG_FILE="logs/api_$(date +%Y%m%d_%H%M%S).log"
mkdir -p logs
uv run uvicorn api:app --host 0.0.0.0 --port 8000 --log-level debug --access-log 2>&1 | tee "$LOG_FILE" &
API_PID=$!

# 保留 PID 文件
echo $API_PID > /tmp/voice_assistant_api.pid
echo "📝 后端日志: $LOG_FILE"

# 等待后端启动
echo "⏳ 等待后端就绪..."
sleep 3

# 检查后端是否启动成功
echo "🔍 检查后端状态..."
for i in {1..5}; do
    if curl -s http://localhost:8000/health > /dev/null 2>&1; then
        echo "✅ 后端已就绪 (PID: $API_PID)"
        break
    else
        echo "⏳ 尝试 $i/5 ..."
        sleep 2
    fi
done

# 如果失败，打印进程状态和端口占用
if ! curl -s http://localhost:8000/health > /dev/null 2>&1; then
    echo "❌ 后端启动失败"
    echo ""
    echo "📋 排查信息："
    echo "--- 端口 8000 占用情况 ---"
    netstat -tlnp 2>/dev/null | grep 8000 || ss -tlnp | grep 8000 || echo "无法查看端口占用"
    echo ""
    echo "--- 后端进程 ---"
    ps aux | grep uvicorn | grep -v grep || echo "进程不存在"
    echo ""
    echo "--- 尝试直接启动查看错误 ---"
    cd /mnt/e/Documents/claw/voice_assistant
    uv run uvicorn api:app --host 0.0.0.0 --port 8000 2>&1 | head -30
    kill $API_PID 2>/dev/null
    exit 1
fi

# 启动 Gradio 前端
echo "🌐 启动 Gradio 前端..."
uv run python -m gradio_app.app

# 当前端关闭时，清理后端进程
kill $API_PID 2>/dev/null
echo "👋 已关闭"