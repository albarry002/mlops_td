# ❤️ Cœur & IA — prédiction de maladie cardiaque, projet MLOps

![CI](https://github.com/albarry002/mlops_td/actions/workflows/docker-publish.yml/badge.svg)

Application de machine learning full-stack et dockerisée, réalisée pour le TD 1 de MLOps (Lyon 2).
Elle estime le risque de maladie cardiaque d'un patient à partir de 8 mesures médicales, explique chaque estimation, et réentraîne son modèle automatiquement.

> Projet pédagogique : ce modèle n'est pas un outil de diagnostic médical.

## 🌐 Démo en ligne

L'API est déployée sur Render : **https://heart-api-w8yu.onrender.com/docs**

Ouvrir le lien, déplier **POST /predict**, cliquer sur **Try it out** puis **Execute** pour obtenir une prédiction.

- Render déploie directement l'image `ghcr.io/albarry002/mlops_td-server:latest`, construite et publiée par la CI (voir [CI/CD](#cicd)).
- Offre gratuite : le service s'endort après une période d'inactivité. La première requête peut prendre environ une minute, le temps qu'il redémarre.
- Il n'y a ni MongoDB ni MLflow en ligne : l'API utilise le modèle de secours `model.pkl`, et `GET /historique` renvoie une liste vide.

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

Six services, lancés ensemble par `docker compose` :

```
                        ┌──────────────┐
 Navigateur ──────────► │    client    │  Streamlit, :8501
                        └──────┬───────┘
                               │ POST /predict, GET /historique, GET /update-model
                        ┌──────▼───────┐       ┌──────────┐
                        │    server    │ ────► │  mongo   │  historique des estimations
                        │   FastAPI    │       └──────────┘
                        └──────┬───────┘
                               │ charge le modèle @champion
                        ┌──────▼───────┐
                        │    mlflow    │  suivi des entraînements + registre de modèles, :5000
                        └──────▲───────┘
                               │ enregistre chaque nouveau modèle
                        ┌──────┴───────┐       ┌──────────┐
                        │   trainer    │ ◄──── │ prefect  │  planification + interface, :4200
                        │  (flow.py)   │       └──────────┘
                        └──────────────┘
```

| Service | Rôle | Port |
|---|---|---|
| `client` | interface Streamlit : formulaire, résultat sur papier ECG, explication, historique | 8501 |
| `server` | API FastAPI : prédiction, explication, historique, rechargement du modèle | 8000 |
| `mongo` | base MongoDB : historique des estimations, conservé dans le volume `mongo-data` | interne |
| `mlflow` | serveur MLflow : runs, métriques, registre de modèles, conservés dans le volume `mlflow-data` | 5000 |
| `prefect` | serveur Prefect : planification et historique des réentraînements | 4200 |
| `trainer` | exécute `flow.py`, qui relance `train.py` toutes les 5 minutes | — |

- **Architecture 3-tiers** : l'interface ne parle qu'à l'API, et seule l'API accède à MongoDB. MongoDB n'est pas exposé hors du réseau Docker.
- **Démarrage ordonné** : chaque service a un *healthcheck*. `server` attend que `mongo` et `mlflow` répondent, puis `client` et `trainer` attendent `server`.

## Données et modèle

- Dataset : [Heart Disease, Cleveland (UCI)](https://archive.ics.uci.edu/dataset/45/heart+disease), 303 patients, 164 sains et 139 malades.
- Features : `age`, `sex`, `cp` (type de douleur thoracique), `trestbps` (tension au repos), `chol` (cholestérol), `thalach` (fréquence cardiaque max), `exang` (angine à l'effort), `oldpeak` (dépression du segment ST).
- `server/train.py` compare une régression logistique et un Random Forest par validation croisée à 5 plis (environ 75 %), et enregistre chaque run dans MLflow avec ses paramètres et ses métriques (accuracy, précision, recall, F1).

### Promotion conditionnelle

Le meilleur modèle de chaque entraînement est inscrit dans le registre MLflow `heart-disease-model`, mais il ne devient **`@champion`** que si son score de validation croisée **dépasse** celui du champion actuel. Chaque version porte une étiquette `decision` (`promu` ou `rejeté`).
L'API charge toujours le modèle `@champion`. Si MLflow est indisponible, elle utilise `model.pkl`, qui suit le dernier champion.

### Explication des prédictions

Pour chaque mesure du patient, l'API calcule de combien le risque changerait si cette mesure était à la valeur médiane des patients d'entraînement. L'interface affiche les 4 mesures qui pèsent le plus, en points de risque.

## Lancer le projet

Prérequis : Git et Docker Desktop démarré.

```bash
git clone https://github.com/albarry002/mlops_td.git
cd mlops_td
docker compose up -d --build
```

Le premier démarrage prend environ une minute : chaque service attend que ses dépendances soient prêtes. Suivre l'état avec `docker compose ps` : les services passent à `(healthy)`.

| Interface | Adresse |
|---|---|
| Application Cœur & IA | http://localhost:8501 |
| Documentation de l'API | http://localhost:8000/docs |
| MLflow | http://localhost:5000 |
| Prefect | http://localhost:4200 |

Au tout premier lancement, le registre MLflow est vide : l'API utilise `model.pkl` en attendant le premier réentraînement (voir [Tester le projet](#tester-le-projet), étape 5).

Arrêter : `docker compose down` (ajouter `-v` pour effacer aussi l'historique, les runs MLflow et les exécutions Prefect).

## Tester le projet

### 1. Vérifier les 6 conteneurs

```bash
docker compose ps
```

`mongo`, `mlflow`, `prefect` et `server` doivent être `(healthy)`, `client` et `trainer` `Up`.

### 2. Tester l'API depuis la documentation

Ouvrir http://localhost:8000/docs, déplier **POST /predict**, cliquer sur **Try it out**, puis **Execute**.
Le corps de la requête est pré-rempli avec un exemple.

| Patient | Corps de la requête | Réponse attendue |
|---|---|---|
| à risque | `{"age": 55, "sex": 1, "cp": 4, "trestbps": 140, "chol": 250, "thalach": 140, "exang": 1, "oldpeak": 1.5}` | `"classe": "Malade"` |
| sain | `{"age": 40, "sex": 0, "cp": 3, "trestbps": 120, "chol": 200, "thalach": 175, "exang": 0, "oldpeak": 0}` | `"classe": "Sain"` |
| invalide | même corps avec `"age": 500` | erreur **422** expliquant que l'âge doit être ≤ 100 |

Exemple de réponse :

```json
{
  "classe": "Malade",
  "probabilite_malade": 0.87,
  "modele": "MLflow heart-disease-model v7",
  "facteurs": [
    {"variable": "thalach", "valeur": 140, "impact": 0.18},
    {"variable": "cp", "valeur": 4, "impact": 0.11}
  ]
}
```

`impact` est l'écart de probabilité si la mesure était à sa valeur médiane : positif, elle augmente le risque ; négatif, elle le diminue.

### 3. Tester l'interface

Ouvrir http://localhost:8501, renseigner les mesures du patient, puis cliquer sur **Estimer le risque**.
Le risque s'affiche sur un papier d'électrocardiogramme, avec un tracé qui suit la fréquence cardiaque et l'abaissement du segment ST du patient, puis les mesures qui pèsent le plus. L'estimation apparaît dans **Dernières estimations**.

### 4. Vérifier les données dans MongoDB et leur persistance

```bash
docker compose exec mongo mongosh --quiet --eval "db.getSiblingDB('test_database').predictions.countDocuments()"
docker compose down
docker compose up -d
```

L'historique est toujours affiché dans l'interface : MongoDB écrit ses données dans le volume `mongo-data`, qui survit à la suppression des conteneurs.

### 5. Déclencher un réentraînement

1. Sur http://localhost:4200, ouvrir **Deployments**, puis `toutes-les-5-minutes`, et cliquer sur **Run** puis **Quick run**. Sans action, il se lance de toute façon toutes les 5 minutes.
2. L'exécution passe à **Completed**, et ses logs montrent la sortie de `train.py` et la décision de promotion.
3. Sur http://localhost:5000, ouvrir **Models**, puis `heart-disease-model` : la nouvelle version apparaît, avec son étiquette `decision`.
4. Dans l'interface, cliquer sur **Charger le dernier modèle** dans la barre latérale : l'API recharge le modèle `@champion` sans redémarrer.

## Routes de l'API

| Méthode | Route | Rôle |
|---|---|---|
| GET | `/` | test de santé : `{"message": "Hello World"}` |
| POST | `/predict` | prédit `Sain` ou `Malade`, renvoie la probabilité, le modèle utilisé et les facteurs explicatifs, et enregistre l'estimation |
| GET | `/historique` | 20 dernières estimations enregistrées dans MongoDB |
| GET | `/update-model` | recharge le modèle `@champion` depuis MLflow |
| GET | `/add/{fruit}` | partie 2 du TD : ajoute un fruit dans MongoDB |
| GET | `/list` | partie 2 du TD : liste les fruits |

## Réentraîner le modèle à la main

Nécessite [uv](https://docs.astral.sh/uv/), une connexion internet (les données sont téléchargées depuis l'UCI) et le service `mlflow` lancé.

```bash
cd server
uv run train.py
```

Le script affiche les scores des deux modèles, enregistre les runs dans MLflow, puis indique si le nouveau modèle est promu `@champion` ou rejeté.

## CI/CD

À chaque push sur `main`, GitHub Actions (`.github/workflows/docker-publish.yml`) :

1. lance les tests de l'API (`server/test_app.py`, avec pytest) contre un MongoDB de service ;
2. si tous les tests passent, construit et publie les deux images sur GitHub Container Registry, avec le tag `latest` et l'identifiant du commit :
   - `ghcr.io/albarry002/mlops_td-server`
   - `ghcr.io/albarry002/mlops_td-client`

Si un test échoue, aucune image n'est publiée.

Lancer l'application à partir des images publiées, sans les construire :

```bash
docker compose -f docker-compose.ghcr.yml pull
docker compose -f docker-compose.ghcr.yml up -d
```

## Lancer en local, sans Docker (développement)

MLflow et un MongoDB de développement tournent dans Docker, l'API et l'interface en local :

```bash
# Terminal 1 : MLflow (via le compose) et un MongoDB accessible depuis Windows
docker compose up -d mlflow
docker run -d --name mongo-dev -p 27017:27017 mongo

# Terminal 2 : API
cd server
MONGO_HOST=127.0.0.1 MLFLOW_TRACKING_URI=http://127.0.0.1:5000 uv run uvicorn --reload app:app

# Terminal 3 : interface
cd client
API_URL=http://localhost:8000 uv run streamlit run app.py
```

Lancer les tests de l'API (avec le MongoDB de développement) :

```bash
cd server
MONGO_HOST=127.0.0.1 uv run pytest -v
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
| l'interface affiche « L'API ne répond pas » | attendre la fin du démarrage (`docker compose ps`), puis recharger la page ; sinon `docker compose logs server` |
| l'API répond « fichier model.pkl » au lieu d'une version MLflow | le registre est vide : lancer un réentraînement (étape 5 des tests), puis **Charger le dernier modèle** |
| le code modifié n'est pas pris en compte | relancer avec `docker compose up -d --build` |

## Structure

```
mlops_td
├── .github/workflows/
│   └── docker-publish.yml   # CI/CD : tests, puis publication des images
├── td/                      # Partie 1 : premier Dockerfile
│   ├── main.py
│   └── Dockerfile
├── server/                  # API FastAPI, entraînement et réentraînement
│   ├── app.py               # routes /predict, /historique, /update-model
│   ├── train.py             # entraîne, enregistre dans MLflow, promotion conditionnelle
│   ├── flow.py              # flow Prefect : relance train.py toutes les 5 minutes
│   ├── test_app.py          # tests de l'API (pytest)
│   ├── explore.py           # exploration du dataset
│   ├── model.pkl            # modèle de secours, suit le dernier champion
│   └── Dockerfile
├── client/                  # Interface Streamlit
│   ├── app.py
│   ├── .streamlit/config.toml   # thème de l'interface
│   └── Dockerfile
├── docker-compose.yml       # les 6 services, images construites à partir du code
└── docker-compose.ghcr.yml  # déploiement à partir des images publiées sur ghcr.io
```
