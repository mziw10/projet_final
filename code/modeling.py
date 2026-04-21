import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, roc_curve, auc
import joblib
import os

# Configuration de l'experience MLflow
EXPERIMENT_NAME = "Spotify_Hit_Optimized"

def plot_confusion_matrix(y_true, y_pred, model_name):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', cbar=False)
    plt.title(f'Confusion Matrix: {model_name}')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()
    filename = f"data/cm_{model_name}.png"
    plt.savefig(filename)
    plt.close()
    return filename

def plot_roc_curve(y_true, y_prob, model_name):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color='forestgreen', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='grey', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve: {model_name}')
    plt.legend(loc="lower right")
    filename = f"data/roc_{model_name}.png"
    plt.savefig(filename)
    plt.close()
    return filename

def run_optimized_experiment(model_name, base_model, param_grid, X_train, X_test, y_train, y_test):
    mlflow.set_experiment(EXPERIMENT_NAME)
    
    with mlflow.start_run(run_name=model_name):
        # Pipeline avec SMOTE intégré
        pipeline = ImbPipeline(steps=[
            ('smote', SMOTE(random_state=42)),
            ('classifier', base_model)
        ])
        
        # Grid Search pour trouver les meilleurs hyperparamètres
        print(f"Lancement de GridSearchCV pour {model_name}...")
        grid_search = GridSearchCV(pipeline, param_grid, cv=3, scoring='f1', n_jobs=-1)
        grid_search.fit(X_train, y_train)
        
        best_model = grid_search.best_estimator_
        
        # Log des meilleurs parametres
        mlflow.log_params(grid_search.best_params_)
        
        # Predictions et Metriques
        y_pred = best_model.predict(X_test)
        y_prob = best_model.predict_proba(X_test)[:, 1] if hasattr(best_model, "predict_proba") else None
        
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("f1_score", f1)
        
        print(f"[{model_name}] Accuracy: {acc:.4f}, F1: {f1:.4f}")
        
        # Sauvegarde et Log des Graphiques
        cm_path = plot_confusion_matrix(y_test, y_pred, model_name)
        mlflow.log_artifact(cm_path)
        
        if y_prob is not None:
            roc_path = plot_roc_curve(y_test, y_prob, model_name)
            mlflow.log_artifact(roc_path)
            
        # Log du Modele dans MLflow
        mlflow.sklearn.log_model(best_model, name="model")
        
        return best_model, f1

if __name__ == "__main__":
    # 1. Chargement des donnees (deja scalees par preprocessing.py)
    data_dir = "data"
    X_train = pd.read_csv(f"{data_dir}/X_train.csv")
    X_test = pd.read_csv(f"{data_dir}/X_test.csv")
    y_train = pd.read_csv(f"{data_dir}/y_train.csv").values.ravel()
    y_test = pd.read_csv(f"{data_dir}/y_test.csv").values.ravel()

    # 2. Configuration des modeles
    models_config = {
        "RandomForest_Optimized": {
            "model": RandomForestClassifier(random_state=42),
            "params": {
                'classifier__n_estimators': [50, 100],
                'classifier__max_depth': [10, None]
            }
        },
        "XGBoost_Optimized": {
            "model": XGBClassifier(eval_metric='logloss', random_state=42),
            "params": {
                'classifier__n_estimators': [50, 100],
                'classifier__learning_rate': [0.1]
            }
        }
    }

    best_overall_model = None
    best_f1 = -1

    for name, config in models_config.items():
        model, f1 = run_optimized_experiment(name, config["model"], config["params"], X_train, X_test, y_train, y_test)
        if f1 > best_f1:
            best_f1 = f1
            best_overall_model = model

    # --- 3. Ensemble Stacking (Final) ---
    print("\nEntraînement de l'Ensemble Stacking...")
    with mlflow.start_run(run_name="Stacking_Ensemble"):
        estimators = [
            ('rf', RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)),
            ('xgb', XGBClassifier(n_estimators=100, learning_rate=0.1, random_state=42))
        ]
        stacking_model = StackingClassifier(estimators=estimators, final_estimator=LogisticRegression())
        stacking_model.fit(X_train, y_train)
        
        y_pred = stacking_model.predict(X_test)
        f1_stack = f1_score(y_test, y_pred)
        mlflow.log_metric("f1_score", f1_stack)
        mlflow.sklearn.log_model(stacking_model, name="stacking_model")
        
        if f1_stack > best_f1:
            best_overall_model = stacking_model
            best_f1 = f1_stack

    # 4. Sauvegarde finale du meilleur modele
    if best_overall_model:
        joblib.dump(best_overall_model, f"{data_dir}/best_model.pkl")
        print(f"\nMeilleur modele sauvegarde : F1={best_f1:.4f}")

    print("\nModelisation optimisee terminee.")
