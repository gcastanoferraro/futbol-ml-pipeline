# ⚽ Football Match Predictor — GCP ML Pipeline

Pipeline ML end-to-end en Google Cloud Platform para predecir resultados de partidos de fútbol europeo.

## Arquitectura

```
Kaggle CSV → Cloud Storage → BigQuery (raw)
    → BigQuery SQL (feature engineering)
        → Python (entrenamiento XGBoost/RandomForest)
            → Cloud Run (API FastAPI)
                → Logging + monitoreo
```

## Fases del proyecto

1. **EDA** — Exploración y limpieza de datos con pandas
2. **Feature Engineering** — Transformaciones en BigQuery SQL
3. **Modelado** — Entrenamiento y evaluación con scikit-learn
4. **Serving** — API de predicción con FastAPI
5. **Deploy** — Cloud Run + Cloud Functions
6. **Monitoreo** — Logging de predicciones

## Dataset

[Club Football Match Data (2000-2025)](https://www.kaggle.com/datasets/adamgbor/club-football-match-data-2000-2025)

## Setup local

```bash
pip install -r requirements.txt
jupyter notebook
```

## Stack

- Python 3.11+
- pandas, scikit-learn, xgboost, matplotlib, seaborn
- BigQuery, Cloud Storage, Cloud Run
- FastAPI
- Jupyter Notebooks
