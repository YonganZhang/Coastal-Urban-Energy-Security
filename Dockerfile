FROM python:3.10-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
COPY requirements.txt .
RUN python3 -m pip install --no-cache-dir -r requirements.txt
COPY src/ src/
COPY tables/ tables/
COPY tests/ tests/
COPY pytest.ini .
CMD ["python3", "src/run_capsule_validation.py"]
