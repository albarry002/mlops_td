FROM python:3.13-slim
COPY --from=ghcr.io/astral-sh/uv:0.13.5 /uv /uvx /bin/

WORKDIR /app 
COPY pyproject.toml uv.lock /app/
RUN uv sync --locked --no-install-project

COPY main.py main.py

CMD ["uv", "run", "main.py"]