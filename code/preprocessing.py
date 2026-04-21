import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from imblearn.over_sampling import SMOTE
import joblib
import os

def preprocess_spotify_data(input_path="data/Spotify_Music.csv", output_dir="data"):
    print(f"--- Debut du Pretraitement : {input_path} ---")
    df = pd.read_csv(input_path)
    
    # 1. Nettoyage
    if df.columns[0] == 'Unnamed: 0' or df.columns[0] == '':
        df = df.drop(df.columns[0], axis=1)
    
    # Suppression des doublons basés sur track_id
    df = df.drop_duplicates(subset=['track_id'])

    # Suppression des lignes avec valeurs manquantes
    df = df.dropna()

    # 2. Feature Engineering
    # On cree une colonne binaire 'is_hit' (Popularite > 50)
    df['is_hit'] = (df['popularity'] > 50).astype(int)

    # 3. Encodage
    df['explicit'] = df['explicit'].astype(int)
    le = LabelEncoder()
    df['genre_encoded'] = le.fit_transform(df['track_genre'])
    joblib.dump(le, f"{output_dir}/genre_encoder.pkl")

    # 4. Selection des caracteristiques
    X = df.drop(['track_id', 'artists', 'album_name', 'track_name', 'track_genre', 'popularity', 'is_hit'], axis=1)
    y = df['is_hit'] # Changement pour la classification (SMOTE)

    # 5. Split Train/Test
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 6. Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    joblib.dump(scaler, f"{output_dir}/scaler.pkl")

    # 7. Sauvegarde
    pd.DataFrame(X_train_scaled, columns=X.columns).to_csv(f"{output_dir}/X_train.csv", index=False)
    pd.DataFrame(X_test_scaled, columns=X.columns).to_csv(f"{output_dir}/X_test.csv", index=False)
    y_train.to_csv(f"{output_dir}/y_train.csv", index=False)
    y_test.to_csv(f"{output_dir}/y_test.csv", index=False)

    print("Pretraitement termine (SMOTE sera gere par le pipeline de modelisation).")

if __name__ == "__main__":
    preprocess_spotify_data()
