FROM python:3.12.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

ENV MISSIONDESK_PROJECT_ROOT=/app

COPY pyproject.toml README.md ./
COPY src ./src
COPY data ./data
COPY streamlit_app.py monitoring_dashboard.py ./

RUN pip install --upgrade pip==25.1.1 && pip install .

EXPOSE 8501 8502

HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"

CMD ["streamlit", "run", "streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501"]
