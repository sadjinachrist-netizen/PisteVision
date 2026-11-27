# PisteVision — image pour Hugging Face Spaces (SDK Docker, processeur gratuit)
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face exécute le conteneur avec l'utilisateur 1000
RUN useradd -m -u 1000 user
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user . .
USER user

# Données d'exécution dans /tmp : remises à zéro à chaque redémarrage du Space (suffisant pour une démo).
# PV_ADMIN_PASSWORD se règle dans Settings > Variables and secrets du Space.
ENV PYTHONUNBUFFERED=1 \
    PV_RUNTIME=/tmp/pistevision \
    PV_DEMO=1 \
    PV_DEMO_VIDEO=/home/user/app/demo/test_piste.mp4

EXPOSE 7860
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860", "--proxy-headers", "--forwarded-allow-ips", "*"]
