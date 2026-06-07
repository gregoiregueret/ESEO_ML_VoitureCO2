"""
save_model.py — Entraînement et sauvegarde du modèle CO2
---------------------------------------------------------
Ce script reproduit les étapes essentielles du notebook :
chargement, nettoyage, entraînement du meilleur modèle,
puis sauvegarde des fichiers .pkl dans le dossier models/.

Il est exécuté par le conteneur model-loader au démarrage.
"""

import pandas as pd
import numpy as np
import joblib
import json
import os
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor

print("Démarrage de l'entraînement du modèle...")

# ------------------------------------------------------------------
# 1. Chargement des données
# ------------------------------------------------------------------
df_raw = pd.read_csv("data/Base_donnee_vehicule.csv", sep=';', encoding='latin-1')
print(f"Données chargées : {df_raw.shape[0]:,} lignes")

# ------------------------------------------------------------------
# 2. Nettoyage
# ------------------------------------------------------------------
df = df_raw.copy()

cols_a_supprimer = ['cnit', 'tvv', 'dscom', 'puiss_heure',
                    'mrq_utac', 'mod_utac', 'lib_mod_doss', 'date_maj']
df = df.drop(columns=cols_a_supprimer, errors='ignore')

str_cols = df.select_dtypes(include='object').columns
for col in str_cols:
    df[col] = df[col].str.strip()

# Feature engineering
df['type_boite']  = df['typ_boite_nb_rapp'].str[0]
df['nb_rapports'] = pd.to_numeric(df['typ_boite_nb_rapp'].str[1:].str.strip(), errors='coerce')
df['norme_euro']  = df['champ_v9'].str.extract(r'(EURO\d+)')
df['masse_moy']   = (df['masse_ordma_min'] + df['masse_ordma_max']) / 2

def simplifier_carburant(e):
    if '/' in str(e):
        return e.split('/')[0]
    return e
df['energ_simple'] = df['energ'].apply(simplifier_carburant)

# Retrait des électriques et des lignes sans cible
df_clean = df.dropna(subset=['co2_mixte']).copy()
df_clean = df_clean[~df_clean['energ_simple'].isin(['EL', 'EE'])].copy()
print(f"Dataset après nettoyage : {len(df_clean):,} véhicules")

# ------------------------------------------------------------------
# 3. Préparation des données
# ------------------------------------------------------------------
FEATURES_NUM = ['puiss_admin', 'puiss_max', 'masse_moy', 'nb_rapports']
FEATURES_CAT = ['energ_simple', 'type_boite', 'norme_euro', 'hybride']
TARGET       = 'co2_mixte'

df_model = df_clean[FEATURES_NUM + FEATURES_CAT + [TARGET]].copy()
df_model = df_model.dropna(subset=FEATURES_NUM + [TARGET])
for col in FEATURES_CAT:
    df_model[col] = df_model[col].fillna(df_model[col].mode()[0])

X = df_model[FEATURES_NUM + FEATURES_CAT]
y = df_model[TARGET]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

preprocesseur = ColumnTransformer(transformers=[
    ('num', StandardScaler(),                                           FEATURES_NUM),
    ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), FEATURES_CAT)
])
preprocesseur.fit(X_train)
X_train_t = preprocesseur.transform(X_train)

# ------------------------------------------------------------------
# 4. Entraînement du modèle retenu
# ------------------------------------------------------------------
# On utilise le Gradient Boosting avec les hyperparamètres optimaux
# trouvés dans le notebook (à adapter selon tes résultats réels).
modele = GradientBoostingRegressor(
    n_estimators=200,
    learning_rate=0.1,
    max_depth=4,
    subsample=0.8,
    random_state=42
)
modele.fit(X_train_t, y_train)
print("Modèle entraîné.")

# ------------------------------------------------------------------
# 5. Sauvegarde
# ------------------------------------------------------------------
os.makedirs("models", exist_ok=True)

joblib.dump(modele,        "models/modele_co2.pkl")
joblib.dump(preprocesseur, "models/preprocesseur.pkl")

features_info = {
    "features_numeriques":   FEATURES_NUM,
    "features_categorielles": FEATURES_CAT,
    "target":     TARGET,
    "nom_modele": "Gradient Boosting (optimisé)"
}
with open("models/features_info.json", "w") as f:
    json.dump(features_info, f, indent=2, ensure_ascii=False)

print("Fichiers sauvegardés dans models/ :")
print("  - modele_co2.pkl")
print("  - preprocesseur.pkl")
print("  - features_info.json")
print("Prêt pour l'API.")
