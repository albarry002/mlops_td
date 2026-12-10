"""Entraîne un modèle qui prédit une maladie cardiaque et crée model.pkl.
"""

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
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=5, random_state=42),
}
scores = {}
for nom, modele in modeles.items():
    scores[nom] = cross_val_score(modele, X_train, y_train, cv=5).mean()
    print(f"{nom} : {scores[nom]:.1%} (validation croisée)")

# 4. Entraîner le meilleur sur tout le jeu d'entraînement
meilleur = max(scores, key=scores.get)
model = modeles[meilleur].fit(X_train, y_train)

# 5. Évaluer sur le jeu de test, jamais vu pendant l'entraînement
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"\nModèle retenu : {meilleur}")
print(f"Accuracy sur le jeu de test : {accuracy:.1%}\n")
print(classification_report(y_test, y_pred, target_names=["Sain", "Malade"]))

# 6. Sauvegarder le modèle et les infos utiles à l'API
joblib.dump(
    {"model": model, "features": FEATURES, "classes": ["Sain", "Malade"],
     "accuracy": accuracy, "nom_modele": meilleur},
    "model.pkl",
)
print("Modèle sauvegardé dans model.pkl")