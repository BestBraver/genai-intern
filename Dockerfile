# Agent HTTP API 容器镜像
# 核心代码只用 Python 标准库，无需 pip install，构建快、体积小。
FROM python:3.12-slim

# 日志不缓冲（docker logs 能实时看到）；不在镜像里生成 .pyc
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

# 只复制运行必需的四个路径，而不是 COPY . 。
# 这样 .env（密钥）、_push/、cv-portfolio/、tests/ 天然不会进镜像——
# 即使 .dockerignore 写漏了也安全，这是纵深防御。
COPY config.py ./
COPY src/ ./src/
COPY scripts/api_server.py ./scripts/
COPY data/index.json ./data/
COPY data/raw/ ./data/raw/

# 非 root 用户运行，降低容器被突破后的权限风险
RUN useradd -m -u 10001 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

# 容器内部自检（127.0.0.1 指容器内，不是宿主机）
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)" || exit 1

# --host 0.0.0.0 是必需的：默认 127.0.0.1 只监听容器 loopback，
# 即使 docker run -p 映射了端口，宿主机也访问不到。
#
# 这里不写 --mock：容器内默认没有 .env，config.API_KEY 为空时 Agent 自动回退规则 mock；
# 若用 -e API_KEY=... 或挂载 .env 注入密钥，则自动改走真实模型。
CMD ["python", "scripts/api_server.py", "--host", "0.0.0.0", "--port", "8000"]
