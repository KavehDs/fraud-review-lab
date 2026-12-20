FROM python:3.13-slim AS dashboard
WORKDIR /app
COPY reports/dashboard.html ./index.html
USER 10001
EXPOSE 8080
CMD ["python", "-m", "http.server", "8080", "--bind", "0.0.0.0"]

FROM python:3.13-slim AS research
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /lab
ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY fraudlab/ ./fraudlab/
COPY scripts/verify.py ./scripts/
COPY reports/results.json ./reports/
CMD ["python", "scripts/verify.py"]
