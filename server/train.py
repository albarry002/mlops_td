"""Entraîne un modèle qui prédit une maladie cardiaque et crée model.pkl.
"""
import sys

# Windows : forcer l'UTF-8 pour que les émojis affichés par MLflow ne fassent pas planter le script
sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")
import os

import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from sklearn.metrics import f1_score, precision_score, recall_score
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
COLONNES = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
            "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target"]
FEATURES = ["age", "sex", "cp", "trestbps", "chol", "thalach", "exang", "oldpeak"]

# 1. Charger les données
df = pd.read_csv(URL, names=COLONNES, na_values="?")
df["target"] = (df["target"] > 0).astype(int)   # 0 = sain, 1 = malade
X, y = df[FEATURES], df["target"]

# 2. Garder 20 % des patients de côté pour le test final
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Comparer deux modèles par validation croisée
modeles = {
    "Régression logistique": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "Random Forest": RandomForestClassifier(n_estimators=500, max_depth=4, random_state=42),
}

# 3. Connexion au serveur MLflow
mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
mlflow.set_experiment("maladie-cardiaque")

# 4. Un run MLflow par modèle
resultats = {}
for nom, modele in modeles.items():
    with mlflow.start_run(run_name=nom):
        cv = cross_val_score(modele, X_train, y_train, cv=5).mean()
        modele.fit(X_train, y_train)
        y_pred = modele.predict(X_test)

        metriques = {
            "cv_accuracy": cv,
            "test_accuracy": accuracy_score(y_test, y_pred),
            "test_precision": precision_score(y_test, y_pred),
            "test_recall": recall_score(y_test, y_pred),
            "test_f1": f1_score(y_test, y_pred),
        }
        mlflow.log_param("modele", nom)
        mlflow.log_param("features", ",".join(FEATURES))
        mlflow.log_metrics(metriques)

        info = mlflow.sklearn.log_model(
            modele, "model",
            input_example=X_train.head(3),
            skops_trusted_types=["sklearn.tree._tree.Tree"],  # créé par nous : on l'approuve
        )
        resultats[nom] = {"cv": cv, "uri": info.model_uri, "modele": modele}
        print(f"{nom} : CV {cv:.1%} | test {metriques['test_accuracy']:.1%}")

# 5. Inscrire le nouveau modèle, puis le promouvoir seulement s'il bat le champion
NOM_MODELE = "heart-disease-model"
client = MlflowClient()

meilleur = max(resultats, key=lambda n: resultats[n]["cv"])
nouveau_score = resultats[meilleur]["cv"]
version = mlflow.register_model(resultats[meilleur]["uri"], NOM_MODELE)

try:
    champion = client.get_model_version_by_alias(NOM_MODELE, "champion")
    score_champion = client.get_run(champion.run_id).data.metrics.get("cv_accuracy", -1)
except mlflow.exceptions.MlflowException:
    champion, score_champion = None, -1          # pas encore de champion : le premier gagne

if nouveau_score > score_champion:
    client.set_registered_model_alias(NOM_MODELE, "champion", version.version)
    client.set_model_version_tag(NOM_MODELE, version.version, "decision", "promu")
    ancien = f"v{champion.version} ({score_champion:.1%})" if champion else "aucun"
    print(f"✅ v{version.version} promue @champion : {nouveau_score:.1%} contre {ancien}")

    # 6. model.pkl (modèle de secours de l'API) suit toujours le champion
    model = resultats[meilleur]["modele"]
    joblib.dump(
        {"model": model, "features": FEATURES, "classes": ["Sain", "Malade"],
         "accuracy": accuracy_score(y_test, model.predict(X_test)), "nom_modele": meilleur,
         "references": X_train.median().to_dict()},
        "model.pkl",
    )
    print("Modèle sauvegardé dans model.pkl")
else:
    client.set_model_version_tag(NOM_MODELE, version.version, "decision", "rejeté")
    print(f"⛔ v{version.version} rejetée : {nouveau_score:.1%}, "
          f"le champion v{champion.version} fait {score_champion:.1%}")
