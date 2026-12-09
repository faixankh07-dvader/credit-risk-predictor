FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    API_URL=http://api:8000
WORKDIR /srv

COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt

COPY app/ app/
COPY results/model_comparison.csv results/model_comparison.csv
COPY results/test_costs.csv results/test_costs.csv
COPY images/model_comparison.png images/model_comparison.png
COPY MODEL_CARD.md MODEL_CARD.md

RUN useradd --create-home appuser
USER appuser

EXPOSE 8501
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
