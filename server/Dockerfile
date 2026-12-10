FROM python:3.13-slim
COPY --from=ghcr.io/astral-sh/uv:0.13.5 /uv /uvx /bin/

WORKDIR /app
COPY pyproject.toml uv.lock /app/
RUN uv sync --locked --no-install-project

COPY app.py model.pkl /app/

CMD ["uv", "run", "uvicorn", "--host", "0.0.0.0", "--port", "8000", "app:app"]