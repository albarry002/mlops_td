import os
from datetime import datetime
from typing import Literal
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field
from pymongo import MongoClient
from pymongo.errors import PyMongoError

app = FastAPI(title="API Maladie cardiaque")

# MongoDB
# MONGO_HOST vide = pas de base de données (par exemple sur Hugging Face)
MONGO_HOST = os.getenv("MONGO_HOST", "mongo")
if MONGO_HOST:
    client = MongoClient(MONGO_HOST, 27017, serverSelectionTimeoutMS=3000)
    db = client.test_database
    fruits = db.test_collection
    predictions = db.predictions
else:
    fruits = predictions = None


# chargement du modele
# ---------- Modèle ----------
bundle = joblib.load("model.pkl")      # modèle de secours, et liste des features
FEATURES = bundle["features"]
CLASSES = bundle["classes"]            # ["Sain", "Malade"]
REFERENCES = bundle.get("references", {})   # médiane de chaque mesure, pour les explications

MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "")
MODEL_NAME = "heart-disease-model"
MODEL_ALIAS = "champion"


def charger_modele():
    """Charge le modèle @champion depuis MLflow, ou model.pkl si MLflow est indisponible."""
    if MLFLOW_URI:
        try:
            mlflow.set_tracking_uri(MLFLOW_URI)
            m = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{MODEL_ALIAS}")
            version = MlflowClient().get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS).version
            return m, f"MLflow {MODEL_NAME} v{version}"
        except Exception as e:
            print(f"MLflow indisponible ({e}) : chargement de model.pkl")
    return bundle["model"], "fichier model.pkl"


model, source_modele = charger_modele()


class Patient(BaseModel):
    age: int = Field(ge=18, le=100, description="Âge", examples=[55])
    sex: Literal[0, 1] = Field(description="1 = homme, 0 = femme", examples=[1])
    cp: Literal[1, 2, 3, 4] = Field(
        description="Douleur thoracique : 1 typique, 2 atypique, 3 non angineuse, 4 asymptomatique",
        examples=[4])
    trestbps: int = Field(ge=80, le=220, description="Tension au repos (mm Hg)", examples=[140])
    chol: int = Field(ge=100, le=600, description="Cholestérol (mg/dl)", examples=[250])
    thalach: int = Field(ge=60, le=220, description="Fréquence cardiaque max", examples=[140])
    exang: Literal[0, 1] = Field(description="Angine à l'effort : 1 oui, 0 non", examples=[1])
    oldpeak: float = Field(ge=0, le=7, description="Dépression ST à l'effort", examples=[1.5])


@app.get("/")
def read_root():
    return {"message": "Hello World"}

def expliquer(donnees: dict, proba: float) -> list[dict]:
    """Pour chaque mesure : de combien le risque change si on la remplace par la médiane ?"""
    facteurs = []
    for f in FEATURES:
        if f not in REFERENCES:
            continue
        modifie = {**donnees, f: REFERENCES[f]}
        X_ref = pd.DataFrame([modifie])[FEATURES]
        proba_ref = float(model.predict_proba(X_ref)[0][1])
        facteurs.append({"variable": f, "valeur": donnees[f],
                         "impact": round(proba - proba_ref, 3)})
    # les mesures qui pèsent le plus en premier, qu'elles augmentent ou diminuent le risque
    return sorted(facteurs, key=lambda x: abs(x["impact"]), reverse=True)

@app.post("/predict")
def predict(patient: Patient):
    donnees = patient.model_dump()
    X = pd.DataFrame([donnees])[FEATURES]          # mêmes colonnes, même ordre qu'à l'entraînement
    proba = float(model.predict_proba(X)[0][1])    # probabilité de la classe 1 = malade
    classe = CLASSES[int(proba >= 0.5)]

    if predictions is not None:
        try:
            predictions.insert_one({**donnees, "classe": classe,
                                    "probabilite_malade": round(proba, 3), "date": datetime.now()})
        except PyMongoError:
            pass  # la prédiction est renvoyée même si la base est indisponible

    return {"classe": classe, "probabilite_malade": round(proba, 3), "modele": source_modele, "facteurs": expliquer(donnees, proba)}


@app.get("/historique")
def historique():
    if predictions is None:
        return []
    return list(predictions.find({}, {"_id": False}).sort("date", -1).limit(20))


@app.get("/update-model")
def update_model():
    """Recharge le modèle @champion depuis MLflow, sans redémarrer l'API."""
    global model, source_modele
    model, source_modele = charger_modele()
    return {"modele": source_modele}

# Routes de la partie 2
@app.get("/add/{fruit}")
def add_fruit(fruit: str):
    fruits.insert_one({"fruit": fruit})
    return list(fruits.find({}, {"_id": False}))


@app.get("/list")
def list_fruits():
    return list(fruits.find({}, {"_id": False}))