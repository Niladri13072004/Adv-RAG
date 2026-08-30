FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

ENV HF_HOME=/opt/huggingface
RUN python -c "from langchain_huggingface import HuggingFaceEmbeddings; from sentence_transformers import CrossEncoder; HuggingFaceEmbeddings(model_name='BAAI/bge-small-en-v1.5'); CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"

COPY . .

ENV PYTHONUNBUFFERED=1
EXPOSE 7860

CMD ["python", "main.py"]
