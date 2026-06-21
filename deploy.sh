#!/bin/bash
# Deploy Football Predictor to Google Cloud Run
# Prerequisitos: gcloud CLI instalado y autenticado

PROJECT_ID="tu-project-id"  # Cambiar por tu project ID de GCP
REGION="us-central1"
SERVICE_NAME="football-predictor"
IMAGE_NAME="gcr.io/$PROJECT_ID/$SERVICE_NAME"

echo "1. Building Docker image..."
docker build -t $IMAGE_NAME .

echo "2. Pushing to Container Registry..."
docker push $IMAGE_NAME

echo "3. Deploying to Cloud Run..."
gcloud run deploy $SERVICE_NAME \
  --image $IMAGE_NAME \
  --platform managed \
  --region $REGION \
  --allow-unauthenticated \
  --memory 512Mi \
  --cpu 1 \
  --max-instances 3

echo "✓ Deploy complete!"
gcloud run services describe $SERVICE_NAME --region $REGION --format="value(status.url)"
