FROM python:3.11-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HOME=/app/cache PORT=8000 AIR_LOCAL_FILES_ONLY=false AIR_LOW_MEMORY=true
COPY requirements*.txt ./
RUN pip install --no-cache-dir torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements-models.txt
COPY . .
RUN useradd -m -u 10001 farmer && mkdir -p /app/runtime /app/models /app/cache \
 && chown -R farmer:farmer /app
USER farmer
EXPOSE 8000
CMD ["sh", "-c", "python -m uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
