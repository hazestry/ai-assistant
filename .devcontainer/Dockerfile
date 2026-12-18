FROM mcr.microsoft.com/devcontainers/python:1-3.12-bookworm

USER root
RUN apt-get update \
    && apt-get install -y --no-install-recommends zstd \
    && curl --fail --show-error --location --retry 3 https://ollama.com/install.sh -o /tmp/ollama-install.sh \
    && sh /tmp/ollama-install.sh \
    && rm /tmp/ollama-install.sh \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*
USER vscode
