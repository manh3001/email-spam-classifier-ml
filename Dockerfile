FROM python:3.12-slim AS base
WORKDIR /app
ENV PYTHONPATH=/app/src PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src src

FROM base AS train
COPY data data
RUN python -m spam_classifier.cli train

FROM base AS runtime
RUN useradd --create-home --uid 1000 app
COPY --from=train /app/models models
ENV SPAM_HOST=0.0.0.0 PORT=8000
USER app
EXPOSE 8000
CMD ["python", "-m", "spam_classifier.api"]
