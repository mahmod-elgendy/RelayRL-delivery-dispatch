FROM python:3.11-slim

ENV HOME=/tmp HF_HOME=/tmp/hf MPLCONFIGDIR=/tmp/mpl XDG_CACHE_HOME=/tmp/cache TORCH_HOME=/tmp/torch \
    PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
WORKDIR /app

# CPU-only PyTorch first, so the pin in requirements.txt is already satisfied.
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir torch==2.8.0 --index-url ${TORCH_INDEX}
COPY requirements.txt requirements-dev.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . /app
RUN useradd --uid 10001 --no-create-home app && mkdir -p /data /out && chown app /out
USER 10001

EXPOSE 8501
HEALTHCHECK --interval=15s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/', timeout=4)"
CMD ["sh", "/app/entrypoint.sh"]
