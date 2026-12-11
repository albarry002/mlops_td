import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://server:8000")

DOULEURS = {1: "Angine typique", 2: "Angine atypique",
            3: "Douleur non angineuse", 4: "Asymptomatique"}

st.set_page_config(page_title="Cœur & IA", page_icon="❤️", layout="wide")
st.title("❤️ Prédiction de maladie cardiaque - V2")
st.caption("Projet pédagogique MLOps : ce modèle n'est pas un outil de diagnostic médical.")

# ---------- Barre latérale : gestion du modèle ----------
with st.sidebar:
    st.header("🧠 Modèle")
    if st.button("🔄 Mettre à jour le modèle", use_container_width=True):
        try:
            r = requests.get(f"{API_URL}/update-model", timeout=60)
            r.raise_for_status()
            st.success(f"Modèle chargé : {r.json()['modele']}")
        except requests.RequestException as e:
            st.error(f"Mise à jour impossible : {e}")

# ---------- Formulaire : les 8 features du modèle ----------
col1, col2 = st.columns(2)
with col1:
    st.subheader("👤 Patient")
    age = st.slider("Âge", 18, 100, 55)
    sex = st.radio("Sexe", [1, 0], format_func=lambda v: "Homme" if v else "Femme", horizontal=True)
    cp = st.selectbox("Type de douleur thoracique", list(DOULEURS), format_func=DOULEURS.get)
    exang = st.radio("Angine déclenchée par l'effort ?", [0, 1],
                     format_func=lambda v: "Oui" if v else "Non", horizontal=True)
with col2:
    st.subheader("🩺 Mesures")
    trestbps = st.slider("Tension au repos (mm Hg)", 80, 220, 130)
    chol = st.slider("Cholestérol (mg/dl)", 100, 600, 240)
    thalach = st.slider("Fréquence cardiaque maximale", 60, 220, 150)
    oldpeak = st.slider("Dépression du segment ST à l'effort", 0.0, 7.0, 1.0, step=0.1)

# ---------- Appel à l'API ----------
if st.button("🔮 Prédire", type="primary", use_container_width=True):
    patient = {"age": age, "sex": sex, "cp": cp, "trestbps": trestbps,
               "chol": chol, "thalach": thalach, "exang": exang, "oldpeak": oldpeak}
    try:
        r = requests.post(f"{API_URL}/predict", json=patient, timeout=10)
        r.raise_for_status()
        resultat = r.json()
        proba = resultat["probabilite_malade"]
        if resultat["classe"] == "Malade":
            st.error(f"### ⚠️ Risque de maladie cardiaque : {proba:.0%}")
        else:
            st.success(f"### ✅ Pas de maladie détectée (risque : {proba:.0%})")
        st.progress(proba)
        st.caption(f"Prédiction faite par : {resultat['modele']}")
    except requests.RequestException as e:
        st.error(f"Impossible de contacter l'API : {e}")

# ---------- Historique (lu dans MongoDB, via l'API) ----------
st.divider()
st.subheader("🕓 Dernières prédictions")
try:
    historique = requests.get(f"{API_URL}/historique", timeout=10).json()
    if historique:
        st.dataframe(historique, use_container_width=True, hide_index=True)
    else:
        st.info("Aucune prédiction pour l'instant.")
except requests.RequestException:
    st.warning("Historique indisponible.")