# Optional container path. The venv path in the README is primary; this exists so the
# service can run without a local Python toolchain. Build the index at run time (the
# vectorstore/ directory is gitignored and not baked into the image).
FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8000
# Ingest first (needs OPENAI_API_KEY), then serve. Mount or bake the index as you prefer.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
