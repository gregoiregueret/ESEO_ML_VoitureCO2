# Prédiction des émissions CO2 des véhicules

Projet ML + MLOps réalisé dans le cadre du cours Machine Learning / DevOps à l'ESEO.

**Objectif :** prédire les émissions CO2 en cycle mixte (g/km) d'un véhicule à partir de ses caractéristiques techniques, et exposer ce modèle sous forme d'API REST containerisée.

---

## Structure du projet

```
projet-co2/
├── data/                        # Données brutes (non versionnées)
├── models/                      # Modèles .pkl générés (non versionnés)
├── notebooks/
│   └── ML_CO2_vehicules.ipynb   # Notebook d'exploration et de modélisation
├── app/
│   └── main.py                  # API FastAPI
├── save_model.py                # Script d'entraînement et sauvegarde du modèle
├── Dockerfile                   # Image de l'API
├── Dockerfile.model             # Image du service de préparation du modèle
├── docker-compose.yml           # Orchestration des deux services
├── requirements.txt             # Dépendances Python
└── .gitignore
```

---

## Lancer le projet avec Docker Compose

### Prérequis
- [Docker Desktop](https://www.docker.com/products/docker-desktop/) installé
- Le fichier `data/Base_donnee_vehicule.csv` présent localement

### Démarrage en une commande

```bash
docker compose up --build
```

Docker va :
1. Construire les deux images
2. Lancer `model-loader` qui entraîne le modèle et sauvegarde les `.pkl`
3. Attendre que `model-loader` ait fini, puis lancer l'API
4. L'API est disponible sur http://localhost:8000

### Arrêt

```bash
docker compose down
```

---

## Tester l'API

### Vérifier que l'API est active

```bash
curl http://localhost:8000/health
```

Réponse attendue :
```json
{"status": "ok", "modele_charge": true, "modele_nom": "Gradient Boosting (optimisé)"}
```

### Faire une prédiction

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "puiss_admin": 7,
    "puiss_max": 90,
    "masse_moy": 1350,
    "nb_rapports": 6,
    "energ_simple": "GO",
    "type_boite": "M",
    "norme_euro": "EURO6",
    "hybride": "non"
  }'
```

Réponse attendue :
```json
{
  "co2_estime_g_km": 127.4,
  "interpretation": "Faibles émissions (classe B)",
  "modele_utilise": "Gradient Boosting (optimisé)"
}
```

### Interface de documentation interactive

FastAPI génère automatiquement une interface de test à :
```
http://localhost:8000/docs
```

---

## Lancer sans Docker (développement local)

```bash
pip install -r requirements.txt
python save_model.py          # entraîne et sauvegarde le modèle
uvicorn app.main:app --reload # lance l'API en mode développement
```

---

## Données

Source : [data.gouv.fr — Ministère de la Transition Écologique](https://www.data.gouv.fr)  
20 880 véhicules commercialisés en France, cycles d'homologation EURO5 et EURO6.
