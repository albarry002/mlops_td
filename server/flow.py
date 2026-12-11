"""Réentraîne le modèle toutes les 5 minutes avec Prefect.

Lancement : python flow.py
"""

import subprocess
import sys

from prefect import flow, task


@task(retries=2, retry_delay_seconds=30, log_prints=True)
def entrainer_modele():
    """Lance train.py. En cas d'échec, Prefect réessaie 2 fois, à 30 secondes d'intervalle."""
    resultat = subprocess.run(
        [sys.executable, "train.py"],
        capture_output=True, text=True, encoding="utf-8",
    )
    print(resultat.stdout)
    if resultat.returncode != 0:
        raise RuntimeError(resultat.stderr)


@flow(name="reentrainement-maladie-cardiaque", log_prints=True)
def reentrainement():
    entrainer_modele()


if __name__ == "__main__":
    # Crée un deployment planifié toutes les 300 secondes, et l'exécute
    reentrainement.serve(name="toutes-les-5-minutes", interval=300)