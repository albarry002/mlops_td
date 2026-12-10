from fastapi.testclient import TestClient

from app import app

client = TestClient(app)

PATIENT_RISQUE = {"age": 55, "sex": 1, "cp": 4, "trestbps": 140,
                  "chol": 250, "thalach": 140, "exang": 1, "oldpeak": 1.5}
PATIENT_SAIN = {"age": 40, "sex": 0, "cp": 3, "trestbps": 120,
                "chol": 200, "thalach": 175, "exang": 0, "oldpeak": 0}


def test_racine():
    r = client.get("/")
    assert r.status_code == 200
    assert r.json() == {"message": "Hello World"}


def test_predict_renvoie_une_classe():
    r = client.post("/predict", json=PATIENT_RISQUE)
    assert r.status_code == 200
    resultat = r.json()
    assert resultat["classe"] in ["Sain", "Malade"]
    assert 0 <= resultat["probabilite_malade"] <= 1


def test_predict_refuse_un_age_invalide():
    r = client.post("/predict", json={**PATIENT_RISQUE, "age": 500})
    assert r.status_code == 422


def test_historique_contient_les_predictions():
    client.post("/predict", json=PATIENT_SAIN)
    r = client.get("/historique")
    assert r.status_code == 200
    assert len(r.json()) >= 1