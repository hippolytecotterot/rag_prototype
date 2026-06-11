"""
Télécharge le modèle d'embedding depuis HuggingFace et le sauvegarde localement.
À exécuter une seule fois sur la machine avec accès internet.
Le dossier models/ peut ensuite être transféré avec le reste du projet.
"""

from pathlib import Path
from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"
MODEL_DIR = Path("models") / MODEL_NAME

if MODEL_DIR.exists():
    print(f"Le modèle est déjà présent dans '{MODEL_DIR}/'.")
else:
    print(f"Téléchargement de '{MODEL_NAME}' depuis HuggingFace...")
    model = SentenceTransformer(MODEL_NAME)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save(str(MODEL_DIR))
    print(f"Modèle sauvegardé dans '{MODEL_DIR}/'.")

print("Terminé. Vous pouvez transférer le projet complet (models/ + vectorstore/) sur l'autre machine.")
