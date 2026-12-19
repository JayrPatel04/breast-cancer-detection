FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

# CPU-only PyTorch keeps the image small; inference runs comfortably on CPU
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-deps -e .
COPY app ./app
COPY api ./api
COPY configs ./configs
COPY .streamlit ./.streamlit
COPY reports ./reports
COPY artifacts/models ./artifacts/models

RUN useradd -m -u 10001 appuser && chown -R appuser /app
USER appuser
EXPOSE 8501 8000
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.address=0.0.0.0", "--server.headless=true"]
