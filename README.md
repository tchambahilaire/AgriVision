# AgriVision

AgriVision est une plateforme professionnelle de pilotage, de suivi et d'analyse des rendements agricoles.  
Elle permet d'enregistrer des parcelles, de visualiser des indicateurs, de simuler des rendements et d'obtenir des recommandations agronomiques basées sur les données.

## Fonctionnalités

- **Gestion des parcelles** : saisie, consultation, modification et suppression des données
- **Tableau de bord** : statistiques descriptives et visualisations
- **Analyse avancée** :
  - régression linéaire (simple et multiple)
  - ACP (analyse en composantes principales)
  - classification (régression logistique, KNN)
  - clustering (K-Means)
- **Simulation** : estimation du rendement et du revenu potentiel
- **Conseils** : calendrier cultural et recommandations par culture
- **Export / sauvegarde** : export CSV et sauvegarde de la base SQLite
- **API JSON** : endpoints pour statistiques, prédiction et alertes

## Stack technique

- Python / Flask
- SQLite + SQLAlchemy
- Pandas, NumPy, Scikit-learn
- Matplotlib, Seaborn, Plotly
- Bootstrap 5 / Chart.js

## Prérequis

- Python 3.10+ (recommandé)
- `pip`

## Installation

```bash
git clone <url-du-repo>
cd agrivision
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
# .venv\Scripts\activate   # Windows
pip install -r requirements-dev.txt
```

## Configuration

Copiez le fichier d'exemple puis adaptez les valeurs :

```bash
cp .env.example .env
```

Variables disponibles :

| Variable | Description | Valeur par défaut |
|---|---|---|
| `SECRET_KEY` | Clé secrète Flask | `dev-secret-change-me` |
| `DATABASE_URL` | URI de la base de données | `sqlite:///agrivision.db` |
| `FLASK_DEBUG` | Mode debug (`1`/`0`) | `0` |
| `PORT` | Port du serveur | `5000` |
| `ADMIN_PASSWORD` | Mot de passe optionnel pour protéger les actions d'écriture | *(vide = désactivé)* |

## Lancement

```bash
make run
# ou
python app.py
```

Puis ouvrez : [http://127.0.0.1:5000](http://127.0.0.1:5000)

> Important : ne pas ouvrir `templates/index.html` directement dans le navigateur. L'application doit être lancée via Flask.

## Tests

```bash
make test
# ou
python -m pytest -q
```

## Docker

```bash
docker build -t agrivision .
docker run --rm -p 5000:5000 --env-file .env agrivision
```

Avec Docker Compose :

```bash
docker compose up --build
```

## API (aperçu)

| Méthode | Endpoint | Description |
|---|---|---|
| `POST` | `/api/predict` | Estime le rendement (et revenu si prix fourni) |
| `GET` | `/api/region-stats` | Statistiques par région |
| `GET` | `/api/culture-stats` | Statistiques par culture |
| `GET` | `/api/trend` | Tendance des rendements |
| `GET` | `/api/alerts` | Alertes/recommandations |
| `GET` | `/api/advice/<culture>` | Conseil agronomique pour une culture |

## Structure du projet

```text
.
├── app.py                    # Application Flask (routes, modèles, analyses)
├── tests/                    # Tests automatisés (pytest)
├── templates/                # Templates HTML (Jinja2)
├── static/                   # Ressources statiques (images)
├── instance/                 # Base SQLite (créée au runtime)
├── backups/                  # Sauvegardes
├── exports/                  # Exports CSV
├── requirements.txt          # Dépendances Python
├── requirements-dev.txt      # Dépendances de développement
├── Dockerfile                # Image Docker
├── docker-compose.yml        # Lancement Docker Compose
├── Makefile                  # Commandes utiles
├── pyproject.toml            # Métadonnées projet / config tests
├── .env.example              # Exemple de configuration
├── .github/workflows/ci.yml  # CI (tests)
├── CHANGELOG.md              # Historique des versions
├── CONTRIBUTING.md           # Guide de contribution
└── SECURITY.md               # Politique de sécurité
```

## Déploiement

Le projet inclut une configuration `render.yaml` et un `Procfile` pour un déploiement avec Gunicorn.

## Contribution

Voir [CONTRIBUTING.md](CONTRIBUTING.md).  
Pour les questions de sécurité, voir [SECURITY.md](SECURITY.md).

## Notes

- La base de données SQLite est initialisée automatiquement au démarrage.
- Des données de démonstration peuvent être générées depuis l'interface si la base est vide.

## Licence

Ce projet est distribué sous licence MIT. Voir le fichier [LICENSE](LICENSE).
