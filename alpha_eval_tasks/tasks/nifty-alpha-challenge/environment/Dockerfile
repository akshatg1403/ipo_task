FROM python:3.11-slim

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    sudo \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

RUN python -m pip install --upgrade pip && \
    pip install --no-cache-dir \
    numpy \
    pandas \
    scipy

RUN mkdir -p /workdir && chmod 0755 /workdir

RUN useradd -m -s /bin/bash model

ENV WORKDIR=/workdir
WORKDIR /workdir

COPY ./data/train.csv /workdir/data/train.csv

RUN chown -R root:root /workdir/data \
    && chmod -R 755 /workdir/data