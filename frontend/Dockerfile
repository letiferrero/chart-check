# Frontend: the website and the small server that calls the model API.
FROM python:3.12-slim

RUN useradd --create-home app
WORKDIR /app
COPY server.py ./
COPY public ./public

# Hosts such as Cloud Run replace PORT with their own value.
# CHART_API_URL and CHART_API_KEY are given when the container starts.
ENV PYTHONUNBUFFERED=1 HOST=0.0.0.0 PORT=8000

USER app
EXPOSE 8000
CMD ["python", "server.py"]
