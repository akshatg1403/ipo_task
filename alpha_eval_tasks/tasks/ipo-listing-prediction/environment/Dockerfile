FROM python:3.12-slim

RUN pip install --no-cache-dir pandas numpy scikit-learn pytest

WORKDIR /workdir

COPY data/ /workdir/data/

RUN mkdir -p /logs/verifier
