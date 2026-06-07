"""
API de prédiction des émissions CO2 des véhicules
--------------------------------------------------
Ce fichier est le coeur de la partie MLOps du projet.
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
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field


# ------------------------------------------------------------------
# Chargement du modèle au démarrage
# ------------------------------------------------------------------
# On charge le modèle UNE SEULE FOIS au démarrage de l'API (pas à
# chaque requête). C'est important pour les performances : charger
# un Random Forest à chaque appel prendrait plusieurs secondes.

MODEL_DIR = os.getenv("MODEL_DIR", "models")

try:
    modele        = joblib.load(os.path.join(MODEL_DIR, "modele_co2.pkl"))
    preprocesseur = joblib.load(os.path.join(MODEL_DIR, "preprocesseur.pkl"))
    with open(os.path.join(MODEL_DIR, "features_info.json")) as f:
        features_info = json.load(f)
    print(f"Modèle chargé : {features_info['nom_modele']}")
except FileNotFoundError as e:
    print(f"ATTENTION : fichier manquant → {e}")
    modele        = None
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
class VehiculeInput(BaseModel):
    puiss_admin:  float = Field(..., example=7,       description="Puissance administrative (CV fiscaux)")
    puiss_max:    float = Field(..., example=90,      description="Puissance maximale (kW)")
    masse_moy:    float = Field(..., example=1350,    description="Masse moyenne du véhicule (kg)")
    nb_rapports:  float = Field(..., example=6,       description="Nombre de rapports de la boîte")
    energ_simple: str   = Field(..., example="GO",    description="Type de carburant : GO, ES, EH, GH, GN")
    type_boite:   str   = Field(..., example="M",     description="Type de boîte : M=manuelle, A=auto, D=double embrayage, V=CVT")
    norme_euro:   str   = Field(..., example="EURO6", description="Norme d'homologation : EURO5 ou EURO6")
    hybride:      str   = Field(..., example="non",   description="Véhicule hybride : oui / non")


# ------------------------------------------------------------------
# Interface web
# ------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
def interface():
    return """
<!DOCTYPE html>
<html lang="fr">
<head>
    <meta charset="UTF-8">
    <title>Prédiction CO2 Véhicules</title>
    <style>
        body { font-family: Arial, sans-serif; max-width: 600px; margin: 50px auto; padding: 20px; background: #f5f5f5; }
        h1 { color: #2c3e50; text-align: center; }
        .form-group { margin: 15px 0; }
        label { display: block; margin-bottom: 5px; font-weight: bold; color: #555; }
        input, select { width: 100%; padding: 10px; border: 1px solid #ddd; border-radius: 5px; font-size: 14px; box-sizing: border-box; }
        button { width: 100%; padding: 15px; background: #2ecc71; color: white; border: none; border-radius: 5px; font-size: 16px; cursor: pointer; margin-top: 20px; }
        button:hover { background: #27ae60; }
        #resultat { margin-top: 20px; padding: 20px; border-radius: 10px; text-align: center; display: none; }
        .faible { background: #2ecc71; color: white; }
        .moyen  { background: #f39c12; color: white; }
        .eleve  { background: #e74c3c; color: white; }
        .co2-value { font-size: 48px; font-weight: bold; }
        .co2-label { font-size: 18px; margin-top: 10px; }
    </style>
</head>
<body>
    <h1>🚗 Estimation CO2 Véhicule</h1>
    <div class="form-group">
        <label>Puissance administrative (CV)</label>
        <input type="number" id="puiss_admin" value="7">
    </div>
    <div class="form-group">
        <label>Puissance max (kW)</label>
        <input type="number" id="puiss_max" value="90">
    </div>
    <div class="form-group">
        <label>Masse moyenne (kg)</label>
        <input type="number" id="masse_moy" value="1350">
    </div>
    <div class="form-group">
        <label>Nombre de rapports</label>
        <input type="number" id="nb_rapports" value="6">
    </div>
    <div class="form-group">
        <label>Type de carburant</label>
        <select id="energ_simple">
            <option value="GO">Diesel (GO)</option>
            <option value="ES">Essence (ES)</option>
            <option value="EH">Hybride essence (EH)</option>
            <option value="GH">Hybride diesel (GH)</option>
            <option value="GN">GNV (GN)</option>
        </select>
    </div>
    <div class="form-group">
        <label>Type de boîte</label>
        <select id="type_boite">
            <option value="M">Manuelle (M)</option>
            <option value="A">Automatique (A)</option>
            <option value="D">Double embrayage (D)</option>
            <option value="V">CVT (V)</option>
        </select>
    </div>
    <div class="form-group">
        <label>Norme EURO</label>
        <select id="norme_euro">
            <option value="EURO6">EURO6</option>
            <option value="EURO5">EURO5</option>
        </select>
    </div>
    <div class="form-group">
        <label>Hybride</label>
        <select id="hybride">
            <option value="non">Non</option>
            <option value="oui">Oui</option>
        </select>
    </div>
    <button onclick="predire()">🔍 Estimer les émissions CO2</button>
    <div id="resultat">
        <div class="co2-value" id="co2-val"></div>
        <div class="co2-label" id="co2-label"></div>
    </div>
    <script>
        async function predire() {
            const data = {
                puiss_admin:  parseFloat(document.getElementById('puiss_admin').value),
                puiss_max:    parseFloat(document.getElementById('puiss_max').value),
                masse_moy:    parseFloat(document.getElementById('masse_moy').value),
                nb_rapports:  parseFloat(document.getElementById('nb_rapports').value),
                energ_simple: document.getElementById('energ_simple').value,
                type_boite:   document.getElementById('type_boite').value,
                norme_euro:   document.getElementById('norme_euro').value,
                hybride:      document.getElementById('hybride').value
            };
            const response = await fetch('/predict', {
                method: 'POST',
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify(data)
            });
            const result = await response.json();
            const co2 = result.co2_estime_g_km;
            const div = document.getElementById('resultat');
            document.getElementById('co2-val').textContent = co2 + ' g/km';
            document.getElementById('co2-label').textContent = result.interpretation;
            div.className = co2 < 130 ? 'faible' : co2 < 180 ? 'moyen' : 'eleve';
            div.style.display = 'block';
        }
    </script>
</body>
</html>
"""


# ------------------------------------------------------------------
# Endpoint de santé
# ------------------------------------------------------------------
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
@app.post("/predict")
def predict(vehicule: VehiculeInput):

    if modele is None or preprocesseur is None:
        raise HTTPException(
            status_code=503,
            detail="Modèle non disponible. Vérifiez que les fichiers .pkl sont présents dans le dossier models/."
        )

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

    donnees_transformees = preprocesseur.transform(donnees)
    co2_predit = modele.predict(donnees_transformees)[0]
    co2_predit = round(float(co2_predit), 1)

    return {
        "co2_estime_g_km": co2_predit,
        "interpretation":  interpreter_co2(co2_predit),
        "modele_utilise":  features_info.get("nom_modele", "inconnu")
    }


# ------------------------------------------------------------------
# Fonction utilitaire
# ------------------------------------------------------------------
def interpreter_co2(co2: float) -> str:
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