"""
Football Match Predictor API
Serves the trained ML model via FastAPI.
"""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

app = FastAPI(
    title="⚽ Football Match Predictor",
    description="Predice resultados de partidos de fútbol usando ML + odds de apuestas",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Cargar modelo y artefactos ───
MODEL_DIR = Path("models")

try:
    model = joblib.load(MODEL_DIR / "football_predictor_v3.pkl")
    label_encoder = joblib.load(MODEL_DIR / "label_encoder.pkl")
    scaler = joblib.load(MODEL_DIR / "scaler_v3.pkl")
    feature_names = joblib.load(MODEL_DIR / "feature_names_v3.pkl")
    print(f"✓ Modelo cargado: {len(feature_names)} features")
except Exception as e:
    print(f"✗ Error cargando modelo: {e}")
    model = None

# ─── Cargar stats de equipos (último estado conocido) ───
TEAM_STATS = {}

def load_team_stats():
    """Carga stats precalculadas de los equipos desde el CSV procesado."""
    global TEAM_STATS
    csv_path = Path("data/raw_matches.csv")
    if not csv_path.exists():
        print("⚠ No se encontró raw_matches.csv, /predict-by-name no disponible")
        return
    
    raw = pd.read_csv(csv_path)
    raw["Date"] = pd.to_datetime(raw["Date"], format="mixed", dayfirst=True)
    raw = raw.sort_values("Date")
    
    # Calcular últimas stats por equipo
    window = 5
    team_history = {}
    
    for _, row in raw.iterrows():
        home = row.get("HomeTeam")
        away = row.get("AwayTeam")
        ftr = row.get("FTR", "D")
        hg = row.get("FTHG", 0) or 0
        ag = row.get("FTAG", 0) or 0
        
        if not home or not away:
            continue
        
        for team in [home, away]:
            if team not in team_history:
                team_history[team] = []
        
        h_pts = 3.0 if ftr == "H" else 1.0 if ftr == "D" else 0.0
        a_pts = 3.0 if ftr == "A" else 1.0 if ftr == "D" else 0.0
        
        team_history[home].append({
            "ppg": h_pts, "win": 1.0 if ftr == "H" else 0.0,
            "goals": hg, "conceded": ag,
        })
        team_history[away].append({
            "ppg": a_pts, "win": 1.0 if ftr == "A" else 0.0,
            "goals": ag, "conceded": hg,
        })
    
    # Guardar últimas N stats por equipo
    for team, history in team_history.items():
        recent = history[-window:]
        if len(recent) >= 3:
            TEAM_STATS[team] = {
                "ppg": np.mean([h["ppg"] for h in recent]),
                "win_pct": np.mean([h["win"] for h in recent]),
                "goals_scored": np.mean([h["goals"] for h in recent]),
                "goals_conceded": np.mean([h["conceded"] for h in recent]),
            }
    
    print(f"✓ Stats cargadas para {len(TEAM_STATS)} equipos")

load_team_stats()


# ─── Schemas ───

class MatchFeatures(BaseModel):
    """Input con features precalculadas (para uso avanzado)."""
    avg_prob_H: float = Field(..., description="Probabilidad implícita de victoria local")
    avg_prob_D: float = Field(..., description="Probabilidad implícita de empate")
    avg_prob_A: float = Field(..., description="Probabilidad implícita de victoria visitante")
    odds_diff_HA: float = Field(0, description="Diferencia prob local - visitante")
    odds_ratio_HA: float = Field(1, description="Ratio prob local / visitante")
    b365_prob_H: float = Field(None, description="Prob Bet365 local")
    b365_prob_D: float = Field(None, description="Prob Bet365 empate")
    b365_prob_A: float = Field(None, description="Prob Bet365 visitante")
    h_ppg: float = Field(None, description="Puntos por partido del local")
    a_ppg: float = Field(None, description="Puntos por partido del visitante")
    h_win_pct: float = Field(None, description="% victorias del local")
    a_win_pct: float = Field(None, description="% victorias del visitante")
    h_goals_scored: float = Field(None, description="Goles promedio del local")
    a_goals_scored: float = Field(None, description="Goles promedio del visitante")
    h_season_pts: float = Field(None, description="Puntos/partido en la temporada del local")
    a_season_pts: float = Field(None, description="Puntos/partido en la temporada del visitante")
    diff_ppg: float = Field(None)
    diff_win_pct: float = Field(None)
    diff_goals: float = Field(None)
    diff_season_pts: float = Field(None)


class MatchByOdds(BaseModel):
    """Input simplificado: solo odds de Bet365."""
    home_team: str = Field(..., description="Nombre del equipo local")
    away_team: str = Field(..., description="Nombre del equipo visitante")
    odd_home: float = Field(..., description="Cuota Bet365 para local (ej: 1.85)")
    odd_draw: float = Field(..., description="Cuota Bet365 para empate (ej: 3.40)")
    odd_away: float = Field(..., description="Cuota Bet365 para visitante (ej: 4.50)")


class MatchByName(BaseModel):
    """Input solo con nombres de equipos."""
    home_team: str = Field(..., description="Nombre del equipo local")
    away_team: str = Field(..., description="Nombre del equipo visitante")


class PredictionResponse(BaseModel):
    home_team: str
    away_team: str
    prediction: str
    probabilities: dict
    confidence: float
    model_version: str = "v3"
    timestamp: str


# ─── Endpoints ───

@app.get("/")
def root():
    return {
        "name": "Football Match Predictor API",
        "version": "1.0.0",
        "model_loaded": model is not None,
        "teams_available": len(TEAM_STATS),
        "endpoints": ["/predict", "/predict-by-odds", "/predict-by-name", "/teams"],
    }


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.get("/teams")
def list_teams():
    """Lista todos los equipos disponibles."""
    return {
        "count": len(TEAM_STATS),
        "teams": sorted(TEAM_STATS.keys()),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict_full(match: MatchFeatures):
    """Predicción con features completas (uso avanzado)."""
    if model is None:
        raise HTTPException(status_code=503, detail="Modelo no disponible")
    
    features = []
    for fname in feature_names:
        val = getattr(match, fname, None)
        features.append(val if val is not None else 0)
    
    X = np.array([features])
    
    # Determinar si escalar
    needs_scaling = hasattr(model, "coef_")  # Logistic Regression
    if needs_scaling:
        X = scaler.transform(X)
    
    pred = model.predict(X)[0]
    label = label_encoder.inverse_transform([pred])[0]
    
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)[0]
        prob_dict = {label_encoder.inverse_transform([i])[0]: round(float(p), 4) for i, p in enumerate(probs)}
    else:
        prob_dict = {"H": 0, "D": 0, "A": 0}
        prob_dict[label] = 1.0
    
    result_map = {"H": "Local", "D": "Empate", "A": "Visitante"}
    
    return PredictionResponse(
        home_team="Local",
        away_team="Visitante",
        prediction=f"{result_map.get(label, label)} ({label})",
        probabilities=prob_dict,
        confidence=round(float(max(prob_dict.values())), 4),
        timestamp=datetime.now().isoformat(),
    )


@app.post("/predict-by-odds", response_model=PredictionResponse)
def predict_by_odds(match: MatchByOdds):
    """Predicción usando cuotas de apuestas + stats históricas."""
    if model is None:
        raise HTTPException(status_code=503, detail="Modelo no disponible")
    
    # Convertir odds a probabilidades
    raw_h = 1.0 / match.odd_home
    raw_d = 1.0 / match.odd_draw
    raw_a = 1.0 / match.odd_away
    total = raw_h + raw_d + raw_a
    
    prob_h = raw_h / total
    prob_d = raw_d / total
    prob_a = raw_a / total
    
    # Buscar stats del equipo si existen
    h_stats = TEAM_STATS.get(match.home_team, {})
    a_stats = TEAM_STATS.get(match.away_team, {})
    
    h_ppg = h_stats.get("ppg", 0)
    a_ppg = a_stats.get("ppg", 0)
    h_win = h_stats.get("win_pct", 0)
    a_win = a_stats.get("win_pct", 0)
    h_goals = h_stats.get("goals_scored", 0)
    a_goals = a_stats.get("goals_scored", 0)
    
    # Construir feature vector según feature_names del modelo
    feature_map = {
        "avg_prob_H": prob_h, "avg_prob_D": prob_d, "avg_prob_A": prob_a,
        "odds_diff_HA": prob_h - prob_a,
        "odds_ratio_HA": prob_h / max(prob_a, 0.01),
        "b365_prob_H": prob_h, "b365_prob_D": prob_d, "b365_prob_A": prob_a,
        "h_ppg": h_ppg, "a_ppg": a_ppg,
        "h_win_pct": h_win, "a_win_pct": a_win,
        "h_goals_scored": h_goals, "a_goals_scored": a_goals,
        "h_season_pts": h_ppg, "a_season_pts": a_ppg,
        "diff_ppg": h_ppg - a_ppg,
        "diff_win_pct": h_win - a_win,
        "diff_goals": h_goals - a_goals,
        "diff_season_pts": h_ppg - a_ppg,
    }
    
    features = [feature_map.get(f, 0) for f in feature_names]
    X = np.array([features])
    
    needs_scaling = hasattr(model, "coef_")
    if needs_scaling:
        X = scaler.transform(X)
    
    pred = model.predict(X)[0]
    label = label_encoder.inverse_transform([pred])[0]
    
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)[0]
        prob_dict = {label_encoder.inverse_transform([i])[0]: round(float(p), 4) for i, p in enumerate(probs)}
    else:
        prob_dict = {"H": 0, "D": 0, "A": 0}
        prob_dict[label] = 1.0
    
    result_map = {"H": f"Gana {match.home_team}", "D": "Empate", "A": f"Gana {match.away_team}"}
    
    return PredictionResponse(
        home_team=match.home_team,
        away_team=match.away_team,
        prediction=f"{result_map.get(label, label)} ({label})",
        probabilities=prob_dict,
        confidence=round(float(max(prob_dict.values())), 4),
        timestamp=datetime.now().isoformat(),
    )


@app.post("/predict-by-name", response_model=PredictionResponse)
def predict_by_name(match: MatchByName):
    """Predicción solo con nombres (sin odds, menor precisión)."""
    if model is None:
        raise HTTPException(status_code=503, detail="Modelo no disponible")
    
    h_stats = TEAM_STATS.get(match.home_team)
    a_stats = TEAM_STATS.get(match.away_team)
    
    if not h_stats:
        raise HTTPException(status_code=404, detail=f"Equipo '{match.home_team}' no encontrado. Usá /teams para ver disponibles.")
    if not a_stats:
        raise HTTPException(status_code=404, detail=f"Equipo '{match.away_team}' no encontrado. Usá /teams para ver disponibles.")
    
    h_ppg = h_stats["ppg"]
    a_ppg = a_stats["ppg"]
    h_win = h_stats["win_pct"]
    a_win = a_stats["win_pct"]
    h_goals = h_stats["goals_scored"]
    a_goals = a_stats["goals_scored"]
    
    # Estimar odds a partir de stats (aproximación simple)
    h_strength = h_ppg / max(h_ppg + a_ppg, 0.1)
    prob_h = 0.35 + h_strength * 0.30  # entre 0.35 y 0.65
    prob_a = 0.35 + (1 - h_strength) * 0.30
    prob_d = 1 - prob_h - prob_a
    prob_d = max(prob_d, 0.15)
    total = prob_h + prob_d + prob_a
    prob_h /= total
    prob_d /= total
    prob_a /= total
    
    feature_map = {
        "avg_prob_H": prob_h, "avg_prob_D": prob_d, "avg_prob_A": prob_a,
        "odds_diff_HA": prob_h - prob_a,
        "odds_ratio_HA": prob_h / max(prob_a, 0.01),
        "b365_prob_H": prob_h, "b365_prob_D": prob_d, "b365_prob_A": prob_a,
        "h_ppg": h_ppg, "a_ppg": a_ppg,
        "h_win_pct": h_win, "a_win_pct": a_win,
        "h_goals_scored": h_goals, "a_goals_scored": a_goals,
        "h_season_pts": h_ppg, "a_season_pts": a_ppg,
        "diff_ppg": h_ppg - a_ppg,
        "diff_win_pct": h_win - a_win,
        "diff_goals": h_goals - a_goals,
        "diff_season_pts": h_ppg - a_ppg,
    }
    
    features = [feature_map.get(f, 0) for f in feature_names]
    X = np.array([features])
    
    needs_scaling = hasattr(model, "coef_")
    if needs_scaling:
        X = scaler.transform(X)
    
    pred = model.predict(X)[0]
    label = label_encoder.inverse_transform([pred])[0]
    
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)[0]
        prob_dict = {label_encoder.inverse_transform([i])[0]: round(float(p), 4) for i, p in enumerate(probs)}
    else:
        prob_dict = {"H": 0, "D": 0, "A": 0}
        prob_dict[label] = 1.0
    
    result_map = {"H": f"Gana {match.home_team}", "D": "Empate", "A": f"Gana {match.away_team}"}
    
    return PredictionResponse(
        home_team=match.home_team,
        away_team=match.away_team,
        prediction=f"{result_map.get(label, label)} ({label})",
        probabilities=prob_dict,
        confidence=round(float(max(prob_dict.values())), 4),
        timestamp=datetime.now().isoformat(),
    )
