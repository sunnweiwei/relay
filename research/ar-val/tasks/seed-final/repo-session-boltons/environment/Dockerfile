FROM python:3.12-slim
RUN pip install --no-cache-dir pytest==8.3.5
COPY app/ /app/
WORKDIR /app
ENV PYTHONPATH=/app
COPY stream/ /app/stream/
