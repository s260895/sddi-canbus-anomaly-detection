FROM python:3.12-slim

WORKDIR /app

COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt

COPY . .

EXPOSE 8501

CMD ["streamlit", "run", "anomaly_app.py", "--server.headless=true", "--server.address=0.0.0.0", "--server.port=8501"]
