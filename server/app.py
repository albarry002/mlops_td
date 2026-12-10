import os
from datetime import datetime
from typing import Literal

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
bundle = joblib.load("model.pkl")
model = bundle["model"]
FEATURES = bundle["features"]
CLASSES = bundle["classes"]   # ["Sain", "Malade"]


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

    return {"classe": classe, "probabilite_malade": round(proba, 3)}


@app.get("/historique")
def historique():
    if predictions is None:
        return []
    return list(predictions.find({}, {"_id": False}).sort("date", -1).limit(20))


# Routes de la partie 2
@app.get("/add/{fruit}")
def add_fruit(fruit: str):
    fruits.insert_one({"fruit": fruit})
    return list(fruits.find({}, {"_id": False}))


@app.get("/list")
def list_fruits():
    return list(fruits.find({}, {"_id": False}))