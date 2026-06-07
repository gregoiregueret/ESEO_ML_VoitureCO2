"""
API de prédiction des émissions CO2 des véhicules
--------------------------------------------------
Ce fichier est le cœur de la partie MLOps du projet.
Il expose notre modèle ML entraîné sous forme d'API REST.

Comment ça marche :
- L'API démarre et charge le modèle + le preprocesseur depuis les fichiers .pkl
- Elle écoute les requêtes sur le port 8000
- On lui envoie les caractéristiques d'un véhicule en JSON
- Elle renvoie le CO2 estimé en g/km
"""

import joblib
import json
import os
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


# ------------------------------------------------------------------
# Chargement du modèle au démarrage
# ------------------------------------------------------------------
# On charge le modèle UNE SEULE FOIS au démarrage de l'API (pas à
# chaque requête). C'est important pour les performances : charger
# un Random Forest à chaque appel prendrait plusieurs secondes.

MODEL_DIR = os.getenv("MODEL_DIR", "models")

try:
    modele       = joblib.load(os.path.join(MODEL_DIR, "modele_co2.pkl"))
    preprocesseur = joblib.load(os.path.join(MODEL_DIR, "preprocesseur.pkl"))
    with open(os.path.join(MODEL_DIR, "features_info.json")) as f:
        features_info = json.load(f)
    print(f"Modèle chargé : {features_info['nom_modele']}")
except FileNotFoundError as e:
    # Si les fichiers .pkl sont absents, l'API démarre quand même
    # mais renvoie une erreur claire à chaque requête.
    print(f"ATTENTION : fichier manquant → {e}")
    modele = None
    preprocesseur = None
    features_info = {}


# ------------------------------------------------------------------
# Création de l'application FastAPI
# ------------------------------------------------------------------
app = FastAPI(
    title="API Prédiction CO2 Véhicules",
    description="Prédit les émissions CO2 (g/km) d'un véhicule à partir de ses caractéristiques techniques.",
    version="1.0.0"
)


# ------------------------------------------------------------------
# Schéma de données d'entrée (Pydantic)
# ------------------------------------------------------------------
# Pydantic valide automatiquement les données envoyées par l'utilisateur.
# Si un champ est manquant ou du mauvais type, FastAPI renvoie une
# erreur 422 claire — pas besoin d'écrire les vérifications à la main.

class VehiculeInput(BaseModel):
    puiss_admin:   float = Field(..., example=7,    description="Puissance administrative (CV fiscaux)")
    puiss_max:     float = Field(..., example=90,   description="Puissance maximale (kW)")
    masse_moy:     float = Field(..., example=1350, description="Masse moyenne du véhicule (kg)")
    nb_rapports:   float = Field(..., example=6,    description="Nombre de rapports de la boîte")
    energ_simple:  str   = Field(..., example="GO", description="Type de carburant : GO, ES, EH, GH, GN…")
    type_boite:    str   = Field(..., example="M",  description="Type de boîte : M=manuelle, A=auto, D=double embrayage, V=CVT")
    norme_euro:    str   = Field(..., example="EURO6", description="Norme d'homologation : EURO5 ou EURO6")
    hybride:       str   = Field(..., example="non",   description="Véhicule hybride : oui / non")


# ------------------------------------------------------------------
# Endpoint de santé
# ------------------------------------------------------------------
# GET /health — permet de vérifier que l'API est bien démarrée.
# C'est la première chose qu'on teste quand on déploie un service.
# Docker peut aussi s'en servir pour savoir si le conteneur est prêt.

@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "modele_charge": modele is not None,
        "modele_nom": features_info.get("nom_modele", "inconnu")
    }


# ------------------------------------------------------------------
# Endpoint de prédiction
# ------------------------------------------------------------------
# POST /predict — c'est le cœur de l'API.
# On reçoit un objet JSON avec les caractéristiques du véhicule,
# on applique le preprocesseur, puis le modèle, et on renvoie le CO2.

@app.post("/predict")
def predict(vehicule: VehiculeInput):

    # Vérification que le modèle est bien chargé
    if modele is None or preprocesseur is None:
        raise HTTPException(
            status_code=503,
            detail="Modèle non disponible. Vérifiez que les fichiers .pkl sont présents dans le dossier models/."
        )

    # Construction du DataFrame d'entrée
    # On reproduit exactement la même structure qu'à l'entraînement.
    donnees = pd.DataFrame([{
        "puiss_admin":  vehicule.puiss_admin,
        "puiss_max":    vehicule.puiss_max,
        "masse_moy":    vehicule.masse_moy,
        "nb_rapports":  vehicule.nb_rapports,
        "energ_simple": vehicule.energ_simple,
        "type_boite":   vehicule.type_boite,
        "norme_euro":   vehicule.norme_euro,
        "hybride":      vehicule.hybride,
    }])

    # Application du preprocesseur (StandardScaler + OneHotEncoder)
    donnees_transformees = preprocesseur.transform(donnees)

    # Prédiction
    co2_predit = modele.predict(donnees_transformees)[0]

    # On arrondit à 1 décimale — plus de précision n'a pas de sens physique
    co2_predit = round(float(co2_predit), 1)

    return {
        "co2_estime_g_km": co2_predit,
        "interpretation": interpreter_co2(co2_predit),
        "modele_utilise": features_info.get("nom_modele", "inconnu")
    }


# ------------------------------------------------------------------
# Fonction utilitaire
# ------------------------------------------------------------------
def interpreter_co2(co2: float) -> str:
    """Donne une interprétation lisible du niveau d'émissions."""
    if co2 < 100:
        return "Très faibles émissions (classe A)"
    elif co2 < 130:
        return "Faibles émissions (classe B)"
    elif co2 < 160:
        return "Émissions modérées (classe C)"
    elif co2 < 200:
        return "Émissions élevées (classe D-E)"
    else:
        return "Très fortes émissions (classe F-G)"
