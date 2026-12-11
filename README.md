# ❤️ Prédiction de maladie cardiaque — projet MLOps

![CI](https://github.com/albarry002/mlops_td/actions/workflows/docker-publish.yml/badge.svg)

Application de machine learning full-stack et dockerisée, réalisée pour le TD 1 de MLOps.
Elle prédit le risque de maladie cardiaque d'un patient à partir de 8 mesures médicales.

> Projet pédagogique : ce modèle n'est pas un outil de diagnostic médical.

## 🌐 Démo en ligne

L'API est déployée sur Render : **https://heart-api-w8yu.onrender.com/docs**

Ouvrir le lien, déplier **POST /predict**, cliquer sur **Try it out** puis **Execute** pour obtenir une prédiction.

- Render déploie directement l'image `ghcr.io/albarry002/mlops_td-server:latest`, construite et publiée par la CI (voir [CI/CD](#cicd)).
- Offre gratuite : le service s'endort après une période d'inactivité. La première requête peut prendre environ une minute, le temps qu'il redémarre.
- Il n'y a pas de MongoDB en ligne (`MONGO_HOST=none`) : l'API prédit normalement, mais `GET /historique` renvoie une liste vide.

Tester l'API en ligne depuis un terminal :

```bash
curl -X POST https://heart-api-w8yu.onrender.com/predict \
  -H "Content-Type: application/json" \
  -d '{"age": 55, "sex": 1, "cp": 4, "trestbps": 140, "chol": 250, "thalach": 140, "exang": 1, "oldpeak": 1.5}'
```

Utiliser l'interface Streamlit locale avec l'API en ligne :

```bash
cd client
API_URL=https://heart-api-w8yu.onrender.com uv run streamlit run app.py
```

## Architecture

```
Navigateur ──► client (Streamlit, :8501) ──► server (FastAPI, :8000) ──► mongo (MongoDB)
                                                    │
                                                    └── model.pkl (Random Forest, scikit-learn)
```

- **client** : interface Streamlit, un widget par feature, résultat et historique.
- **server** : API FastAPI. `POST /predict` renvoie la classe prédite (`Sain` ou `Malade`) et enregistre chaque prédiction dans MongoDB. `GET /historique` renvoie les 20 dernières.
- **mongo** : base de données, joignable seulement par le serveur. Ses données sont conservées dans le volume `mongo-data`.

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

Arrêter : `Ctrl + C`, puis `docker compose down` (ajouter `-v` pour effacer aussi l'historique).

## Tester le projet

Les tests ci-dessous se font pendant que `docker compose up --build` tourne.

### 1. Vérifier que les 3 conteneurs tournent

Dans un second terminal :

```bash
docker ps
```

Trois conteneurs doivent apparaître : `mlops_td-client-1` (port 8501), `mlops_td-server-1` (port 8000) et `mlops_td-mongo-1` (port 27017, interne uniquement).

### 2. Tester l'API depuis la documentation

Ouvrir http://localhost:8000/docs, déplier **POST /predict**, cliquer sur **Try it out**, puis **Execute**.
Le corps de la requête est pré-rempli avec un exemple.

| Patient | Corps de la requête | Réponse attendue |
|---|---|---|
| à risque | `{"age": 55, "sex": 1, "cp": 4, "trestbps": 140, "chol": 250, "thalach": 140, "exang": 1, "oldpeak": 1.5}` | `"classe": "Malade"` |
| sain | `{"age": 40, "sex": 0, "cp": 3, "trestbps": 120, "chol": 200, "thalach": 175, "exang": 0, "oldpeak": 0}` | `"classe": "Sain"` |
| invalide | même corps avec `"age": 500` | erreur **422** expliquant que l'âge doit être ≤ 100 |

La réponse contient la classe prédite et la probabilité de maladie, par exemple :

```json
{"classe": "Malade", "probabilite_malade": 0.87}
```

Puis **GET /historique** → **Try it out** → **Execute** : les prédictions précédentes apparaissent, avec leur date.

### 3. Tester l'API en ligne de commande

Depuis Git Bash, macOS ou Linux (dans PowerShell, `curl` ne fonctionne pas de la même façon) :

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"age": 55, "sex": 1, "cp": 4, "trestbps": 140, "chol": 250, "thalach": 140, "exang": 1, "oldpeak": 1.5}'

curl http://localhost:8000/historique
```

### 4. Tester l'interface

Ouvrir http://localhost:8501, régler les mesures du patient, puis cliquer sur **🔮 Prédire**.
La classe prédite et la probabilité s'affichent, et la prédiction apparaît dans **Dernières prédictions**.

### 5. Vérifier les données dans MongoDB

```bash
docker compose exec mongo mongosh
```

Puis, dans `mongosh` :

```js
use test_database
db.predictions.countDocuments()
db.predictions.find()
exit
```

### 6. Vérifier que l'historique est persistant

```bash
docker compose down
docker compose up
```

L'historique est toujours affiché dans l'interface : MongoDB écrit ses données dans le volume `mongo-data`, qui n'est pas supprimé avec les conteneurs.
Pour repartir de zéro : `docker compose down -v`.

## Routes de l'API

| Méthode | Route | Rôle |
|---|---|---|
| GET | `/` | test de santé : `{"message": "Hello World"}` |
| POST | `/predict` | prédit `Sain` ou `Malade` à partir des 8 features et enregistre la prédiction |
| GET | `/historique` | 20 dernières prédictions enregistrées dans MongoDB |
| GET | `/add/{fruit}` | partie 2 du TD : ajoute un fruit dans MongoDB |
| GET | `/list` | partie 2 du TD : liste les fruits |

## Réentraîner le modèle

Nécessite [uv](https://docs.astral.sh/uv/) et une connexion internet (les données sont téléchargées depuis l'UCI).

```bash
cd server
uv run train.py
```

Le script affiche les scores des deux modèles et l'accuracy sur le jeu de test, puis recrée `model.pkl`.
Relancer ensuite `docker compose up --build` pour copier le nouveau modèle dans l'image.

## Lancer en local, sans Docker (développement)

MongoDB tourne dans Docker, l'API et l'interface en local :

```bash
# Terminal 1 : MongoDB
docker run -d --name mongo -p 27017:27017 mongo

# Terminal 2 : API
cd server
MONGO_HOST=localhost uv run uvicorn --reload --host 0.0.0.0 app:app

# Terminal 3 : interface
cd client
API_URL=http://localhost:8000 uv run streamlit run app.py
```

## Partie 1 : premier Dockerfile (`td/`)

```bash
cd td
docker build -t td:0.1 ./
docker run --rm td:0.1
```

Affiche `Bonjour td!`.

## Dépannage

| Problème | Solution |
|---|---|
| `Cannot connect to the Docker daemon` | démarrer Docker Desktop |
| `port is already allocated` | un autre conteneur utilise le port : `docker ps`, puis `docker stop <nom>` |
| l'interface affiche « Impossible de contacter l'API » | vérifier que le conteneur `server` tourne : `docker compose logs server` |
| le code modifié n'est pas pris en compte | relancer avec `docker compose up --build` |

## Structure

```
mlops_td
├── td/                    # Partie 1 : premier Dockerfile
│   ├── main.py
│   └── Dockerfile
├── server/                # API FastAPI + modèle
│   ├── app.py             # routes /predict, /historique
│   ├── train.py           # entraîne le modèle → model.pkl
│   ├── explore.py         # exploration du dataset
│   ├── model.pkl          # modèle entraîné, copié dans l'image
│   └── Dockerfile
├── client/                # Interface Streamlit
│   ├── app.py
│   └── Dockerfile
└── docker-compose.yml     # Lance mongo + server + client
```
## CI/CD

À chaque push sur `main`, GitHub Actions (`.github/workflows/docker-publish.yml`) :
1. lance les tests de l'API (`server/test_app.py`) avec un MongoDB de service ;
2. si tous les tests passent, construit et publie les images sur GitHub Container Registry :
   - `ghcr.io/albarry002/mlops_td-server`
   - `ghcr.io/albarry002/mlops_td-client`

Lancer l'application à partir des images publiées, sans les construire :
oui a
```bash
docker compose -f docker-compose.ghcr.yml pull
docker compose -f docker-compose.ghcr.yml up
```