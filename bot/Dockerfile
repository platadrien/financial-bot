# Contexte de build = RACINE du repo (le bot importe tools/costs.py) :
#   docker build -f bot/Dockerfile -t trading-bot .
FROM python:3.11-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY bot/requirements.txt ./requirements.txt
RUN pip install --timeout=300 -r requirements.txt

# Uniquement le modèle de coût : pas besoin de TensorFlow dans l'image du bot
COPY tools/costs.py ./tools/costs.py
COPY bot/bot.py ./bot.py

# /data : état de la position + journal des trades (monté en volume)
RUN useradd --create-home --uid 1000 app && mkdir /data && chown app:app /data
USER app

CMD ["python", "bot.py"]
