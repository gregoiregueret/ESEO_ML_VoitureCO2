# =============================================================
# Dockerfile — Image de l'API de prédiction CO2
# =============================================================
#
# Un Dockerfile se lit comme une recette de cuisine exécutée
# de haut en bas. Chaque instruction crée une "couche" dans
# l'image Docker.
#
# Pour construire l'image :
#   docker build -t api-co2 .
#
# Pour lancer le conteneur :
#   docker run -p 8000:8000 api-co2
# =============================================================


# --- 1. Image de base ---
# On part d'une image Python officielle allégée ("slim").
# "slim" = Debian minimal sans les outils de dev inutiles → image plus légère.
FROM python:3.10-slim


# --- 2. Répertoire de travail ---
# On définit /app comme répertoire de travail dans le conteneur.
# Toutes les commandes suivantes s'exécutent depuis ce dossier.
WORKDIR /app


# --- 3. Copie des dépendances EN PREMIER ---
# On copie requirements.txt AVANT le reste du code.
# Pourquoi ? Docker met en cache chaque couche. Si on copiait
# tout le code d'abord, la moindre modification de code
# forcerait une réinstallation de toutes les dépendances.
# En séparant, le cache est réutilisé tant que requirements.txt
# ne change pas — le build est beaucoup plus rapide.
COPY requirements.txt .


# --- 4. Installation des dépendances ---
# --no-cache-dir : n'enregistre pas le cache pip dans l'image
#                  → image plus légère
RUN pip install --no-cache-dir -r requirements.txt


# --- 5. Copie du code de l'application ---
COPY ../../Downloads/projet-co2-2/app ./app/


# --- 6. Port exposé ---
# On indique que le conteneur utilise le port 8000.
# C'est déclaratif (documentation) mais utile pour Docker Compose.
EXPOSE 8000


# --- 7. Commande de démarrage ---
# uvicorn est le serveur ASGI qui fait tourner FastAPI.
# --host 0.0.0.0 : écoute sur toutes les interfaces réseau
#                  (sans ça, l'API n'est pas accessible depuis
#                  l'extérieur du conteneur)
# --port 8000    : port d'écoute
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
