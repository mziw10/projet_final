from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np
import os
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

app = FastAPI(title="Spotify Music Popularity API")

# Configuration CORS pour React
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Servir les fichiers statiques (Frontend)
FRONTEND_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "frontend")
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

# Chargement des artifacts
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")

try:
    model = joblib.load(os.path.join(DATA_DIR, "best_model.pkl"))
    scaler = joblib.load(os.path.join(DATA_DIR, "scaler.pkl"))
    genre_encoder = joblib.load(os.path.join(DATA_DIR, "genre_encoder.pkl"))
    print("Artifacts charges avec succes.")
except Exception as e:
    print(f"Erreur lors du chargement des artifacts : {e}")

class TrackFeatures(BaseModel):
    duration_ms: int
    explicit: bool
    danceability: float
    energy: float
    key: int
    loudness: float
    mode: int
    speechiness: float
    acousticness: float
    instrumentalness: float
    liveness: float
    valence: float
    tempo: float
    time_signature: int
    track_genre: str

@app.get("/")
def read_root():
    return {"message": "Bienvenue sur l'API de prédiction Spotify !"}

@app.get("/genres")
def get_genres():
    return {"genres": list(genre_encoder.classes_)}

@app.post("/predict")
def predict(features: TrackFeatures):
    try:
        # 1. Encodage du genre
        try:
            genre_encoded = genre_encoder.transform([features.track_genre])[0]
        except ValueError:
            genre_encoded = 0

        # 2. Préparation du vecteur
        input_data = pd.DataFrame([{
            "duration_ms": features.duration_ms,
            "explicit": int(features.explicit),
            "danceability": features.danceability,
            "energy": features.energy,
            "key": features.key,
            "loudness": features.loudness,
            "mode": features.mode,
            "speechiness": features.speechiness,
            "acousticness": features.acousticness,
            "instrumentalness": features.instrumentalness,
            "liveness": features.liveness,
            "valence": features.valence,
            "tempo": features.tempo,
            "time_signature": features.time_signature,
            "genre_encoded": genre_encoded
        }])

        # 3. Scaling
        input_scaled = scaler.transform(input_data)

        # 4. Prédiction (Classification)
        prediction = model.predict(input_scaled)
        
        # Probabilité (si supportée par le modèle)
        try:
            proba = model.predict_proba(input_scaled)[0][1]
        except:
            proba = 0.0

        return {
            "predicted_popularity_score": round(float(proba * 100), 2),
            "is_hit": bool(prediction[0])
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
