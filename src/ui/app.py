"""Interface Streamlit : évaluer une réservation avec l'API.

La page ne contient aucun modèle. Elle envoie la réservation à l'API, comme le
ferait le logiciel d'un hôtel, puis affiche la réponse.

Lancement, avec l'API déjà démarrée :
    poetry run streamlit run src/ui/app.py
"""

import os
import time

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
DASHBOARD_URL = "http://localhost:3001/d/hotel-cancellation"

RISKY = {
    "hotel": "City Hotel",
    "lead_time": 200,
    "adr": 95.5,
    "stays_in_weekend_nights": 1,
    "stays_in_week_nights": 2,
    "adults": 2,
    "children": 0,
    "previous_cancellations": 0,
    "days_in_waiting_list": 0,
    "total_of_special_requests": 0,
    "meal": "BB",
    "market_segment": "Online TA",
    "distribution_channel": "TA/TO",
    "deposit_type": "No Deposit",
    "customer_type": "Transient",
    "reserved_room_type": "A",
    "country": "PRT",
}
SAFE = {
    **RISKY,
    "hotel": "Resort Hotel",
    "lead_time": 5,
    "total_of_special_requests": 2,
    "market_segment": "Direct",
    "distribution_channel": "Direct",
    "country": "FRA",
}
EXAMPLES = {"Réservation risquée": RISKY, "Réservation sûre": SAFE}

# Valeurs envoyées à l'API et texte affiché à l'écran.
CHOICES = {
    "hotel": {"City Hotel": "Hôtel en ville", "Resort Hotel": "Hôtel de vacances"},
    "meal": {
        "BB": "Petit déjeuner",
        "HB": "Demi-pension",
        "FB": "Pension complète",
        "SC": "Sans repas",
        "Undefined": "Non précisé",
    },
    "market_segment": {
        "Online TA": "Agence en ligne",
        "Offline TA/TO": "Agence classique",
        "Direct": "Direct",
        "Groups": "Groupe",
        "Corporate": "Entreprise",
        "Complementary": "Offert",
        "Aviation": "Compagnie aérienne",
    },
    "distribution_channel": {
        "TA/TO": "Agence ou tour-opérateur",
        "Direct": "Direct",
        "Corporate": "Entreprise",
        "GDS": "Système de réservation (GDS)",
    },
    "deposit_type": {
        "No Deposit": "Sans acompte",
        "Non Refund": "Non remboursable",
        "Refundable": "Remboursable",
    },
    "customer_type": {
        "Transient": "Individuel",
        "Transient-Party": "Individuel, lié à d'autres",
        "Contract": "Contrat",
        "Group": "Groupe",
    },
}


def fill(example: dict) -> None:
    """Remplit le formulaire avec un exemple et efface l'ancien résultat."""
    st.session_state.update(example)
    st.session_state.pop("result", None)


def number(label: str, field: str, **options) -> None:
    """Champ numérique, jamais négatif."""
    st.number_input(label, min_value=0, step=1, key=field, **options)


def choice(label: str, field: str) -> None:
    """Liste : affiche le texte français, garde la valeur attendue par l'API."""
    texts = CHOICES[field]
    st.selectbox(label, list(texts), format_func=texts.get, key=field)


def read_form() -> dict:
    """Rassemble les 17 champs, dans le format attendu par l'API."""
    booking = {field: st.session_state[field] for field in RISKY}
    booking["country"] = booking["country"].strip().upper()
    booking["reserved_room_type"] = booking["reserved_room_type"].strip().upper()
    return booking


def ask_api(booking: dict) -> dict:
    """Envoie la réservation à l'API et renvoie sa réponse, ou une erreur claire."""
    start = time.perf_counter()
    try:
        response = requests.post(f"{API_URL}/predict", json=booking, timeout=10)
    except requests.RequestException:
        return {"error": f"L'API ne répond pas à l'adresse {API_URL}."}
    if response.status_code == 422:
        fields = [str(e["loc"][-1]) for e in response.json()["detail"]]
        return {"error": f"L'API refuse ces champs : {', '.join(fields)}."}
    if response.status_code == 503:
        return {"error": "L'API répond, mais aucun modèle n'est chargé."}
    if not response.ok:
        return {"error": f"Erreur de l'API (code {response.status_code})."}
    return {
        "booking": booking,
        "answer": response.json(),
        "color": response.headers.get("X-API-Color"),
        "milliseconds": round(1000 * (time.perf_counter() - start)),
    }


def show(result: dict) -> None:
    """Affiche la réponse de l'API."""
    if "error" in result:
        st.error(result["error"])
        return

    answer = result["answer"]
    risk = answer["probability"]
    left, right = st.columns([1, 2], vertical_alignment="center")
    left.metric("Risque d'annulation", f"{100 * risk:.0f} %")
    if answer["will_cancel"]:
        right.warning("**À risque.** Demander un acompte ou relancer le client.")
    else:
        right.success("**Réservation sûre.** Rien à faire.")
    st.progress(risk)

    copy = f" par la copie **{result['color']}**" if result["color"] else ""
    st.caption(f"Réponse de l'API{copy} en {result['milliseconds']} ms.")
    with st.expander("Voir l'échange avec l'API"):
        st.write(f"Envoyé à `POST {API_URL}/predict`")
        st.json(result["booking"])
        st.write("Reçu")
        st.json(answer)
    st.link_button("Voir le tableau de bord Grafana", DASHBOARD_URL)


st.set_page_config(page_title="Risque d'annulation", page_icon="🏨", layout="wide")
if "hotel" not in st.session_state:
    fill(RISKY)

st.title("Risque d'annulation d'une réservation")

columns = st.columns([1, 1, 3])
for column, (name, example) in zip(columns, EXAMPLES.items()):
    column.button(name, on_click=fill, args=(example,), width="stretch")

form, answer_area = st.columns([3, 2], gap="large")

with form.form("booking"):
    # En haut : le résultat apparaît juste à côté, sans faire défiler la page.
    submitted = st.form_submit_button(
        "Évaluer le risque", type="primary", width="stretch"
    )
    one, two, three = st.columns(3)
    with one:
        st.markdown("**Séjour**")
        choice("Hôtel", "hotel")
        number("Réservé combien de jours avant", "lead_time")
        st.number_input("Prix par nuit (€)", min_value=0.0, step=5.0, key="adr")
        number("Nuits en semaine", "stays_in_week_nights")
        number("Nuits le week-end", "stays_in_weekend_nights")
        st.text_input("Type de chambre", max_chars=1, key="reserved_room_type")
    with two:
        st.markdown("**Client**")
        number("Adultes", "adults")
        number("Enfants", "children")
        st.text_input("Pays (code à 3 lettres)", max_chars=3, key="country")
        choice("Type de client", "customer_type")
        number("Annulations passées", "previous_cancellations")
        number("Demandes spéciales", "total_of_special_requests")
    with three:
        st.markdown("**Réservation**")
        choice("Réservé par", "market_segment")
        choice("Canal", "distribution_channel")
        choice("Acompte", "deposit_type")
        choice("Repas", "meal")
        number("Jours en liste d'attente", "days_in_waiting_list")

with answer_area:
    if submitted:
        with st.spinner("L'API calcule..."):
            st.session_state["result"] = ask_api(read_form())
    if "result" in st.session_state:
        show(st.session_state["result"])
    else:
        st.info("Cliquer sur **Évaluer le risque** pour interroger l'API.")
