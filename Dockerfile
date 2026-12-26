FROM python:3.12-slim

WORKDIR /app

# CPU wheel, otherwise pip pulls ~2GB of CUDA libs we never use
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY rag/ rag/
COPY api/ api/
COPY index/ index/
COPY data/ data/
COPY eval/ eval/

# bake the models in so the first request doesn't download them
RUN python -c "from sentence_transformers import CrossEncoder, SentenceTransformer; \
SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'); \
CrossEncoder('cross-encoder/ms-marco-MiniLM-L6-v2')"

EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
