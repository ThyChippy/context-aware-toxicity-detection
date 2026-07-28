# Streamlit mock-lobby demo UI. No torch — it only calls the moderation API
# over HTTP. Build context is this ui/ directory.
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py ./app.py

EXPOSE 8501

# TOXMOD_API_URL is set by docker-compose so the UI can reach the api service.
CMD ["streamlit", "run", "app.py", \
     "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
