import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import missingno as msno
import os

# Configuration des graphiques
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams['figure.figsize'] = (12, 8)

def load_data(path):
    print(f"--- Chargement des données : {path} ---")
    df = pd.read_csv(path)
    # Suppression de la colonne index inutile si elle existe
    if df.columns[0] == 'Unnamed: 0' or df.columns[0] == '':
        df = df.drop(df.columns[0], axis=1)
    return df

def basic_info(df):
    print("\n--- Informations de base ---")
    print(df.info())
    print("\n--- Statistiques descriptives ---")
    print(df.describe())
    print("\n--- Valeurs manquantes ---")
    print(df.isnull().sum())

def visual_eda(df, output_dir="data"):
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Distribution de la popularité
    plt.figure()
    sns.histplot(df['popularity'], kde=True, bins=30, color='skyblue')
    plt.title("Distribution de la Popularité des Morceaux")
    plt.savefig(f"{output_dir}/popularity_dist.png")
    print(f"Graphique sauvegardé : {output_dir}/popularity_dist.png")

    # 2. Corrélation entre variables numériques
    plt.figure(figsize=(12, 10))
    numeric_df = df.select_dtypes(include=['float64', 'int64'])
    sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
    plt.title("Matrice de Corrélation")
    plt.savefig(f"{output_dir}/correlation_matrix.png")
    print(f"Graphique sauvegardé : {output_dir}/correlation_matrix.png")

    # 3. Top 10 des genres les plus représentés
    plt.figure()
    df['track_genre'].value_counts().head(10).plot(kind='bar', color='salmon')
    plt.title("Top 10 des Genres")
    plt.xticks(rotation=45)
    plt.savefig(f"{output_dir}/top_genres.png")
    print(f"Graphique sauvegardé : {output_dir}/top_genres.png")

    # 4. Popularité vs Energie
    plt.figure()
    sns.scatterplot(data=df.sample(2000), x='energy', y='popularity', alpha=0.3)
    plt.title("Popularité vs Énergie (échantillon de 2000)")
    plt.savefig(f"{output_dir}/pop_vs_energy.png")
    print(f"Graphique sauvegardé : {output_dir}/pop_vs_energy.png")

if __name__ == "__main__":
    csv_path = "data/Spotify_Music.csv"
    if os.path.exists(csv_path):
        df_spotify = load_data(csv_path)
        basic_info(df_spotify)
        visual_eda(df_spotify)
        print("\nAnalyse exploratoire terminee.")
    else:
        print(f"Fichier non trouve : {csv_path}")
