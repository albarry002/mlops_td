FROM python:3.13-slim
LABEL org.opencontainers.image.source=https://github.com/albarry002/mlops_td

COPY --from=ghcr.io/astral-sh/uv:0.13.5 /uv /uvx /bin/

WORKDIR /app
COPY pyproject.toml uv.lock /app/
RUN uv sync --locked --no-install-project

COPY .streamlit /app/.streamlit
COPY app.py app.py

CMD ["uv", "run", "streamlit", "run", "app.py", "--server.address", "0.0.0.0", "--server.port", "8501"]