"""Cœur & IA : interface Streamlit qui interroge l'API FastAPI de prédiction."""

import os

import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://server:8000")

DOULEURS = {
    1: "Angine typique",
    2: "Angine atypique",
    3: "Douleur non angineuse",
    4: "Aucune douleur",
}

LIBELLES = {
    "age": ("Âge", lambda v: f"{v} ans"),
    "sex": ("Sexe", lambda v: "Homme" if v == 1 else "Femme"),
    "cp": ("Douleur dans la poitrine", lambda v: DOULEURS.get(v, v)),
    "trestbps": ("Tension au repos", lambda v: f"{v} mm Hg"),
    "chol": ("Cholestérol", lambda v: f"{v} mg/dl"),
    "thalach": ("Fréquence cardiaque max", lambda v: f"{v} battements/min"),
    "exang": ("Douleur à l'effort", lambda v: "Oui" if v == 1 else "Non"),
    "oldpeak": ("Segment ST", lambda v: f"abaissé de {v:.1f} mm"),
}

ROUGE = "#B3123B"   # tracé d'un patient à risque
VERT = "#2F7D5C"    # tracé d'un patient sans signe de maladie
ENCRE = "#1E2A33"   # texte

st.set_page_config(page_title="Cœur & IA", page_icon="❤️", layout="wide")

# ---------- Style ----------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Atkinson+Hyperlegible:ital,wght@0,400;0,700;1,400&display=swap');

html, body, [data-testid="stAppViewContainer"], [data-testid="stSidebar"],
button, input, textarea, select, p, label, li, h1, h2, h3 {
    font-family: 'Atkinson Hyperlegible', system-ui, sans-serif !important;
}
[data-testid="stAppViewContainer"] .block-container { max-width: 1180px; padding-top: 2.5rem; }

.titre { font-size: 2.6rem !important; font-weight: 700; line-height: 1.1 !important; color: #1E2A33; margin: 0 !important; }
.intro { font-size: 1.15rem !important; line-height: 1.5 !important; color: #46535C; max-width: 60ch; margin: .6rem 0 .2rem 0 !important; }
.avertissement { font-size: .9rem !important; color: #6B7780; margin: 0 0 1.6rem 0 !important; }
.groupe { font-size: 1.05rem !important; font-weight: 700; color: #1E2A33; margin: 1.4rem 0 .2rem 0 !important; }
.groupe-aide { font-size: .9rem !important; color: #6B7780; margin: 0 0 .4rem 0 !important; }

/* Le bandeau ECG : papier millimétré d'électrocardiogramme */
.ecg {
    background-color: #FFF8F7;
    background-image:
        linear-gradient(#F1C9C4 1px, transparent 1px),
        linear-gradient(90deg, #F1C9C4 1px, transparent 1px),
        linear-gradient(#F9E4E1 1px, transparent 1px),
        linear-gradient(90deg, #F9E4E1 1px, transparent 1px);
    background-size: 50px 50px, 50px 50px, 10px 10px, 10px 10px;
    border: 1px solid #F1C9C4;
    border-radius: 6px;
    padding: 1.4rem 1.5rem 1rem 1.5rem;
}
.ecg-vide { color: #6B7780; font-size: 1.05rem !important; padding: 3.2rem 0; max-width: 34ch; margin: 0 !important; }
.risque { font-size: 4.6rem !important; font-weight: 700; line-height: 1 !important; margin: 0 !important; letter-spacing: -0.02em; }
.verdict { font-size: 1.3rem !important; font-weight: 700; line-height: 1.3 !important; margin: .5rem 0 0 0 !important; color: #1E2A33; }
.lecture { font-size: .95rem !important; line-height: 1.45 !important; color: #46535C; margin: .3rem 0 .8rem 0 !important; max-width: 52ch; }
.ecg svg { display: block; width: 100%; height: auto; }
.source { font-size: .85rem !important; line-height: 1.4 !important; color: #6B7780; margin: .6rem 0 0 0 !important; }

/* Ce qui pèse dans le résultat */
.facteurs { margin-top: 1.4rem; }
.facteurs-titre { font-size: 1.05rem !important; font-weight: 700; color: #1E2A33; margin: 0 0 .3rem 0 !important; }
.facteur { display: grid; grid-template-columns: minmax(9rem, 13rem) 1fr 5.5rem; align-items: center;
           gap: .9rem; padding: .5rem 0; border-bottom: 1px solid #EDF0F2; }
.f-nom { font-weight: 700; font-size: .95rem; color: #1E2A33; line-height: 1.25; }
.f-val { display: block; font-weight: 400; font-size: .85rem; color: #6B7780; }
.f-barre { height: 8px; background: #F1F3F5; border-radius: 4px; overflow: hidden; }
.f-barre span { display: block; height: 100%; border-radius: 4px; }
.f-pts { text-align: right; font-weight: 700; font-size: .95rem; font-variant-numeric: tabular-nums; }
.facteurs-note { font-size: .85rem !important; color: #6B7780; margin: .6rem 0 0 0 !important; max-width: 60ch; }

@media (prefers-reduced-motion: no-preference) {
    .trace-anim { stroke-dasharray: 1; stroke-dashoffset: 1; animation: dessin 1.6s ease-out forwards; }
    @keyframes dessin { to { stroke-dashoffset: 0; } }
}
</style>
""",
    unsafe_allow_html=True,
)


# ---------- Tracé ECG ----------
def trace_ecg(thalach: int, oldpeak: float, couleur: str, anime: bool = False,
              largeur: int = 640, hauteur: int = 120) -> str:
    """Dessine un tracé ECG stylisé à partir des mesures du patient.

    - l'espacement des battements suit la fréquence cardiaque maximale (thalach) ;
    - le segment ST, juste après le pic, descend d'autant plus que oldpeak est grand.
    Ce n'est pas un vrai ECG : c'est une illustration des deux mesures d'effort.
    """
    base = hauteur * 0.62
    px_par_seconde = 160                      # 1 seconde = 160 px sur le papier
    periode = max(60 / thalach * px_par_seconde, 40)
    st_bas = min(oldpeak, 6) * 6              # dépression du segment ST, en px

    points = [(0, base)]
    x = 8.0
    while x + periode <= largeur:
        p = periode
        points += [
            (x + p * 0.10, base),
            (x + p * 0.16, base - 6),         # onde P
            (x + p * 0.22, base),
            (x + p * 0.30, base),
            (x + p * 0.33, base + 8),         # Q
            (x + p * 0.37, base - 62),        # R
            (x + p * 0.41, base + 18),        # S
            (x + p * 0.45, base + st_bas),    # segment ST
            (x + p * 0.58, base + st_bas),
            (x + p * 0.68, base - 14 + st_bas * 0.3),  # onde T
            (x + p * 0.78, base),
        ]
        x += p
    points.append((largeur, base))
    chemin = " ".join(f"{px:.1f},{py:.1f}" for px, py in points)
    return (
        f'<svg viewBox="0 0 {largeur} {hauteur}" role="img" '
        f'aria-label="Tracé illustrant une fréquence cardiaque de {thalach} battements par minute">'
        f'<polyline class="{"trace-anim" if anime else "trace"}" pathLength="1" '
        f'points="{chemin}" fill="none" stroke="{couleur}" '
        f'stroke-width="2.4" stroke-linejoin="round" stroke-linecap="round"/></svg>'
    )


def lecture_du_trace(thalach: int, oldpeak: float) -> str:
    return (f"Tracé illustratif : {thalach} battements par minute à l'effort, "
            f"segment ST abaissé de {oldpeak:.1f} mm.")


def ligne_facteur(f: dict) -> str:
    """Une ligne : la mesure, une barre, et l'écart de risque en points."""
    nom, formater = LIBELLES.get(f["variable"], (f["variable"], str))
    points = round(f["impact"] * 100)
    couleur = ROUGE if points > 0 else VERT
    signe = "+" if points > 0 else "−"
    largeur = min(abs(points), 40) / 40 * 100      # 40 points ou plus = barre pleine
    sens = "augmente" if points > 0 else "diminue"
    return (f'<div class="facteur" title="Cette mesure {sens} le risque de {abs(points)} points">'
            f'<span class="f-nom">{nom}<span class="f-val">{formater(f["valeur"])}</span></span>'
            f'<span class="f-barre"><span style="width:{largeur:.0f}%;background:{couleur}"></span></span>'
            f'<span class="f-pts" style="color:{couleur}">{signe}{abs(points)} points</span></div>')


# ---------- Appels à l'API, mis en cache ----------
# Streamlit relance tout le script à chaque clic : sans cache, chaque clic
# referait ces appels réseau. Les réponses sont gardées 30 secondes.
# Une fonction qui lève une erreur n'est pas mise en cache : seules les réussites
# sont gardées, et un échec est retenté au clic suivant.
@st.cache_data(ttl=30, show_spinner=False)
def _verifier_api() -> bool:
    requests.get(f"{API_URL}/", timeout=3).raise_for_status()
    return True


def api_disponible() -> bool:
    try:
        return _verifier_api()
    except requests.RequestException:
        return False


@st.cache_data(ttl=30, show_spinner=False)
def _lire_historique() -> list:
    r = requests.get(f"{API_URL}/historique", timeout=10)
    r.raise_for_status()
    donnees = r.json()
    if not isinstance(donnees, list):
        raise ValueError("réponse inattendue")
    return donnees


def charger_historique():
    try:
        return _lire_historique()
    except (requests.RequestException, ValueError):
        return None


# ---------- Barre latérale : le modèle ----------
with st.sidebar:
    st.markdown("### Modèle")
    if api_disponible():
        st.markdown(f"API connectée : `{API_URL}`")
    else:
        st.error(f"L'API ne répond pas à l'adresse {API_URL}. "
                 "Vérifiez que le conteneur server tourne.")

    if "modele" in st.session_state:
        st.markdown(f"Modèle utilisé : **{st.session_state['modele']}**")

    if st.button("Charger le dernier modèle", width="stretch",
                 help="Recharge la version marquée @champion dans le registre MLflow."):
        try:
            r = requests.get(f"{API_URL}/update-model", timeout=60)
            r.raise_for_status()
            st.session_state["modele"] = r.json()["modele"]
            st.success(f"Modèle chargé : {st.session_state['modele']}")
        except requests.RequestException as e:
            st.error(f"Le modèle n'a pas pu être chargé : {e}")

# ---------- En-tête ----------
st.markdown('<p class="titre">Cœur & IA</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="intro">Estimez le risque de maladie cardiaque d\'un patient '
    'à partir de huit mesures prises au repos et à l\'effort.</p>'
    '<p class="avertissement">Projet pédagogique MLOps. '
    'Cette estimation ne remplace pas un avis médical.</p>',
    unsafe_allow_html=True,
)

gauche, droite = st.columns([1, 1.15], gap="large")

# ---------- Formulaire : les 8 features du modèle ----------
with gauche:
    st.markdown('<p class="groupe">Le patient</p>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    age = c1.number_input("Âge", min_value=18, max_value=100, value=55, step=1)
    sex = c2.radio("Sexe", [1, 0], format_func=lambda v: "Homme" if v else "Femme", horizontal=True)

    st.markdown('<p class="groupe">Les symptômes</p>', unsafe_allow_html=True)
    cp = st.selectbox("Douleur dans la poitrine", list(DOULEURS), format_func=DOULEURS.get,
                      help="Angine typique : douleur qui serre la poitrine à l'effort et passe au repos.")
    exang = st.radio("Douleur déclenchée par l'effort", [0, 1],
                     format_func=lambda v: "Oui" if v else "Non", horizontal=True)

    st.markdown('<p class="groupe">Au repos</p>', unsafe_allow_html=True)
    c3, c4 = st.columns(2)
    trestbps = c3.number_input("Tension (mm Hg)", min_value=80, max_value=220, value=130, step=1,
                               help="Tension systolique au repos. Normale : en dessous de 120.")
    chol = c4.number_input("Cholestérol (mg/dl)", min_value=100, max_value=600, value=240, step=1,
                           help="Cholestérol total. Souhaitable : en dessous de 200.")

    st.markdown('<p class="groupe">À l\'effort</p>', unsafe_allow_html=True)
    st.markdown('<p class="groupe-aide">Ces deux mesures dessinent le tracé du résultat.</p>',
                unsafe_allow_html=True)
    thalach = st.slider("Fréquence cardiaque maximale (battements/min)", 60, 220, 150,
                        help="Fréquence la plus haute atteinte pendant l'épreuve d'effort.")
    oldpeak = st.slider("Abaissement du segment ST (mm)", 0.0, 7.0, 1.0, step=0.1,
                        help="Sur l'électrocardiogramme d'effort, un segment ST qui descend "
                             "peut signaler un manque d'oxygène du muscle cardiaque.")

    estimer = st.button("Estimer le risque", type="primary", width="stretch")

patient = {"age": int(age), "sex": sex, "cp": cp, "trestbps": int(trestbps),
           "chol": int(chol), "thalach": thalach, "exang": exang, "oldpeak": oldpeak}

if estimer:
    try:
        r = requests.post(f"{API_URL}/predict", json=patient, timeout=15)
        r.raise_for_status()
        st.session_state["resultat"] = r.json()
        st.session_state["patient"] = patient
        st.session_state["modele"] = st.session_state["resultat"].get("modele", "inconnu")
        _lire_historique.clear()   # la nouvelle estimation doit apparaître tout de suite
    except requests.RequestException as e:
        st.session_state.pop("resultat", None)
        st.error(f"L'estimation a échoué : {e}. Vérifiez que l'API tourne, puis réessayez.")

# ---------- Résultat ----------
with droite:
    st.markdown('<p class="groupe">Résultat</p>', unsafe_allow_html=True)
    resultat = st.session_state.get("resultat")
    if resultat is None:
        st.markdown(
            '<div class="ecg"><p class="ecg-vide">Renseignez les mesures du patient, '
            'puis cliquez sur « Estimer le risque ».</p></div>',
            unsafe_allow_html=True,
        )
    else:
        p = st.session_state["patient"]
        risque = resultat["probabilite_malade"]
        malade = resultat["classe"] == "Malade"
        couleur = ROUGE if malade else VERT
        verdict = ("Signes compatibles avec une maladie cardiaque" if malade
                   else "Pas de signe de maladie cardiaque")
        st.markdown(
            f'<div class="ecg">'
            f'<p class="risque" style="color:{couleur}">{risque:.0%}</p>'
            f'<p class="verdict">{verdict}</p>'
            f'<p class="lecture">Probabilité de maladie estimée par le modèle. '
            f'Au-delà de 50 %, le patient est classé à risque.</p>'
            f'{trace_ecg(p["thalach"], p["oldpeak"], couleur, anime=estimer)}'
            f'<p class="source">{lecture_du_trace(p["thalach"], p["oldpeak"])}</p>'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.caption(f"Estimation faite par {resultat.get('modele', 'un modèle inconnu')}.")

        facteurs = [f for f in resultat.get("facteurs", []) if abs(f["impact"]) >= 0.01][:4]
        if facteurs:
            st.markdown(
                '<div class="facteurs"><p class="facteurs-titre">Ce qui pèse dans ce résultat</p>'
                + "".join(ligne_facteur(f) for f in facteurs)
                + '<p class="facteurs-note">Pour chaque mesure : de combien le risque changerait '
                  'si elle était à la valeur médiane des patients du jeu de données.</p></div>',
                unsafe_allow_html=True,
            )

# ---------- Historique (lu dans MongoDB, via l'API) ----------
st.markdown('<p class="groupe">Dernières estimations</p>', unsafe_allow_html=True)
historique = charger_historique()

if historique is None:
    st.warning("L'historique n'a pas pu être chargé. Vérifiez que l'API tourne.")
elif not historique:
    st.info("Aucune estimation pour l'instant. Votre première estimation apparaîtra ici.")
else:
    df = pd.DataFrame(historique)
    tableau = pd.DataFrame({
        "Date": pd.to_datetime(df["date"]).dt.strftime("%d/%m %H:%M"),
        "Âge": df["age"],
        "Sexe": df["sex"].map({1: "Homme", 0: "Femme"}),
        "Douleur": df["cp"].map(DOULEURS),
        "Fréq. max": df["thalach"],
        "ST": df["oldpeak"],
        "Résultat": df["classe"],
        "Risque": df["probabilite_malade"] * 100,
    })
    st.dataframe(
        tableau, hide_index=True, width="stretch",
        column_config={
            "Risque": st.column_config.ProgressColumn("Risque", min_value=0, max_value=100,
                                                      format="%.0f %%"),
        },
    )
