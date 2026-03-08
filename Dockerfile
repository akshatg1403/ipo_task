FROM python:3.12-slim

WORKDIR /app

RUN pip install --no-cache-dir \
    fastapi \
    uvicorn \
    pandas \
    numpy \
    requests \
    scikit-learn

COPY app/ /app/app/
COPY alpha_eval_tasks/tasks/ipo-listing-prediction/ /app/alpha_eval_tasks/tasks/ipo-listing-prediction/

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "app.server:app", "--host", "0.0.0.0", "--port", "8000"]
