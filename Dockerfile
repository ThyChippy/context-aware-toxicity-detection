# CPU-only image for the moderation API, with the trained model baked in:
#
#   docker build -t toxmod .
#   docker run -p 8000:8000 toxmod
#
# A trained artifact must exist at artifacts/n{N} (matching config/config.yaml)
# before building; it is copied into the image, and the API verifies its
# toxmod_run.json stamp against the baked config at startup.

FROM python:3.11-slim

WORKDIR /app

# Install CPU-only PyTorch first (the default PyPI wheel bundles CUDA and is
# multi-GB); the requirements install then sees torch already satisfied.
COPY requirements.txt ./
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.11.0 \
 && pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY config/ config/
COPY artifacts/ artifacts/

ENV PYTHONPATH=/app/src
EXPOSE 8000

CMD ["uvicorn", "toxmod.service.api:get_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
