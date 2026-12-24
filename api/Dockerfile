FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# System libraries that MediaPipe and OpenCV load
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libegl1 libgles2 libportaudio2 \
    && rm -rf /var/lib/apt/lists/*

COPY model/ model/
COPY app.py index.html ./

# Give the memory of large pictures back to the system instead of keeping it for each thread
ENV MALLOC_MMAP_THRESHOLD_=1000000

USER nobody
EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
