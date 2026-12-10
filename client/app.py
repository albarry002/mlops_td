import os
import requests
import streamlit as st

API_URL = os.getenv("API_URL","http://server:8000")

st.title("🍓 Mes fruits")

fruit = st.text_input("Nom du fruit")

if st.button("Ajouter"):
    if fruit:
        r = requests.get(f"{API_URL}/add/{fruit}")
        st.success(f"{fruit} ajouté !")
        st.balloons()
    else:
        st.warning("Écrivez un fruit d'abord.")

if st.button("Afficher la liste"):
    r = requests.get(f"{API_URL}/list")
    st.write(r.json())
    