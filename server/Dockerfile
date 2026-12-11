FROM python:3.13-slim
LABEL org.opencontainers.image.source=https://github.com/albarry002/mlops_td

COPY --from=ghcr.io/astral-sh/uv:0.13.5 /uv /uvx /bin/

WORKDIR /app
COPY pyproject.toml uv.lock /app/
RUN uv sync --locked --no-install-project --no-dev

COPY app.py train.py flow.py model.pkl /app/

CMD ["uv", "run", "--no-sync", "uvicorn", "--host", "0.0.0.0", "--port", "8000", "app:app"]