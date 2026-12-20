FROM python:3.13-slim
WORKDIR /app
ENV PYTHONPATH=/app/src PYTHONUNBUFFERED=1

COPY requirements-docker.txt .
RUN pip install --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements-docker.txt

COPY src/ src/
COPY app.py .

CMD ["uvicorn", "ecg.api:app", "--host", "0.0.0.0", "--port", "8000"]