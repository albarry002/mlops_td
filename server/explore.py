import pandas as pd

URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
COLONNES = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
            "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target"]

# Le fichier n'a pas d'en-tête, et les valeurs manquantes sont notées "?"
df = pd.read_csv(URL, names=COLONNES, na_values="?")

# 0 = sain, 1 à 4 = malade : on simplifie en 0 / 1
df["target"] = (df["target"] > 0).astype(int)

print("Taille :", df.shape)
print("\nPremières lignes :\n", df.head())
print("\nValeurs manquantes :\n", df.isna().sum())
print("\nRépartition de la cible :\n", df["target"].value_counts())
print("\nMoyennes selon la cible :\n",
      df.groupby("target")[["age", "trestbps", "chol", "thalach", "oldpeak"]].mean().round(1))