"""Tests de l'interface Streamlit, avec une API simulée."""

import ast
from pathlib import Path

import pytest
import requests
from streamlit.testing.v1 import AppTest

from src.api.schemas import Booking

APP = Path(__file__).parents[1] / "src/ui/app.py"


class FakeResponse:
    """Réponse minimale de l'API."""

    def __init__(self, status_code: int, body: dict):
        self.status_code = status_code
        self.ok = status_code < 400
        self.headers = {"X-API-Color": "blue"}
        self._body = body

    def json(self) -> dict:
        return self._body


@pytest.fixture
def api(monkeypatch):
    """Remplace l'API et garde la dernière réservation reçue."""
    state = {"response": FakeResponse(200, {"probability": 0.63, "will_cancel": True})}

    def post(url, json, timeout):
        state["url"], state["booking"] = url, json
        if isinstance(state["response"], Exception):
            raise state["response"]
        return state["response"]

    monkeypatch.setattr(requests, "post", post)
    return state


def open_page() -> AppTest:
    page = AppTest.from_file(APP, default_timeout=30).run()
    assert not page.exception
    return page


def click(page: AppTest, label: str) -> AppTest:
    button = next(b for b in page.button if b.label == label)
    button.click().run()
    assert not page.exception
    return page


def test_prefilled_form_is_accepted_by_the_api_schema(api):
    page = click(open_page(), "Évaluer le risque")
    assert api["url"].endswith("/predict")
    assert set(api["booking"]) == set(Booking.model_fields)
    assert Booking(**api["booking"]).lead_time == 200
    assert page.metric[0].value == "63 %"
    assert "À risque" in page.warning[0].value


def test_safe_example_fills_the_form(api):
    api["response"] = FakeResponse(200, {"probability": 0.03, "will_cancel": False})
    page = click(open_page(), "Réservation sûre")
    assert not page.metric
    click(page, "Évaluer le risque")
    booking = Booking(**api["booking"])
    assert (booking.hotel, booking.lead_time) == ("Resort Hotel", 5)
    assert "sûre" in page.success[0].value


def test_edited_value_is_sent(api):
    page = open_page()
    page.number_input(key="lead_time").set_value(30)
    page.text_input(key="country").set_value("fra")
    click(page, "Évaluer le risque")
    assert api["booking"]["lead_time"] == 30
    assert api["booking"]["country"] == "FRA"


@pytest.mark.parametrize(
    "response, message",
    [
        (requests.ConnectionError(), "ne répond pas"),
        (FakeResponse(422, {"detail": [{"loc": ["body", "country"]}]}), "country"),
        (FakeResponse(503, {}), "aucun modèle"),
        (FakeResponse(500, {}), "500"),
    ],
)
def test_errors_are_explained(api, response, message):
    api["response"] = response
    page = click(open_page(), "Évaluer le risque")
    assert message in page.error[0].value
    assert not page.metric


def test_every_choice_is_accepted_by_the_api_schema(api):
    # Lit CHOICES dans le fichier, sans lancer la page.
    tree = ast.parse(APP.read_text(encoding="utf-8"))
    choices = next(
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign) and node.targets[0].id == "CHOICES"
    )
    click(open_page(), "Évaluer le risque")
    for field, texts in choices.items():
        for value in texts:
            Booking(**{**api["booking"], field: value})
