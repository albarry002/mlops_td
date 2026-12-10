# ❤️ Prédiction de maladie cardiaque — projet MLOps

Application de machine learning full-stack et dockerisée, réalisée pour le TD 1 de MLOps.
Elle prédit le risque de maladie cardiaque d'un patient à partir de 8 mesures médicales.

> Projet pédagogique : ce modèle n'est pas un outil de diagnostic médical.

## Architecture

```
Navigateur ──► client (Streamlit, :8501) ──► server (FastAPI, :8000) ──► mongo (MongoDB)
                                                    │
                                                    └── model.pkl (Random Forest, scikit-learn)
```

- **client** : interface Streamlit, un widget par feature, résultat et historique.
- **server** : API FastAPI. `POST /predict` renvoie la classe prédite (`Sain` ou `Malade`) et enregistre chaque prédiction dans MongoDB. `GET /historique` renvoie les 20 dernières.
- **mongo** : base de données, joignable seulement par le serveur. Ses données sont conservées dans un volume.

## Données et modèle

- Dataset : [Heart Disease, Cleveland (UCI)](https://archive.ics.uci.edu/dataset/45/heart+disease), 303 patients.
- Features : `age`, `sex`, `cp` (type de douleur thoracique), `trestbps` (tension au repos), `chol` (cholestérol), `thalach` (fréquence cardiaque max), `exang` (angine à l'effort), `oldpeak` (dépression ST).
- `server/train.py` compare une régression logistique et un Random Forest par validation croisée (environ 75 %), puis sauvegarde le meilleur dans `server/model.pkl`.

## Lancer le projet

Prérequis : Git et Docker Desktop démarré.

```bash
git clone https://github.com/albarry002/mlops_td.git
cd mlops_td
docker compose up --build
```

- Interface : http://localhost:8501
- Documentation de l'API : http://localhost:8000/docs

Arrêter : `Ctrl + C`, puis `docker compose down` (ajouter `-v` pour effacer l'historique).

## Tester l'API

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"age": 55, "sex": 1, "cp": 4, "trestbps": 140, "chol": 250, "thalach": 140, "exang": 1, "oldpeak": 1.5}'
```

## Réentraîner le modèle

Nécessite [uv](https://docs.astral.sh/uv/).

```bash
cd server
uv run train.py
```

Puis relancer `docker compose up --build`.

## Structure

```
mlops_td
├── td/                  # Partie 1 : premier Dockerfile
├── server/              # API FastAPI, train.py, model.pkl
├── client/              # Interface Streamlit
└── docker-compose.yml   # Lance mongo + server + client
```