# Provenance: written in this repository, for a made-up baseline task.
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends jq zip
RUN python -m pip install --no-cache-dir numpy scipy pandas
WORKDIR /app
COPY inputs /app/inputs
