FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# build the DB and train the baseline model at image build time so the
# container is ready to serve on first run
RUN python db/load_to_db.py && python src/train_sklearn.py

EXPOSE 8501

CMD ["streamlit", "run", "app/app.py", "--server.address=0.0.0.0", "--server.port=8501"]
