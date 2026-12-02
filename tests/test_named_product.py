"""A leaflet answer needs a named medicine: "can I drink water?" must not be answered from a random leaflet."""
import pytest

from app import config, rag

SOURCE = {"drug": "ФОСФО-СОДА", "group": "ua:sodium phosphate|oral liquid", "inn": "sodium phosphate", "en": "",
          "form": "oral liquid", "section": "Dosage", "text": "Take the dose with a glass of water.",
          "url": "https://example.org/fosfo", "source": "MOZ", "market": "ua", "score": 0.66}


@pytest.fixture
def strict(monkeypatch):
    monkeypatch.setattr(config, "REQUIRE_NAMED_PRODUCT", True)
    calls = {"search": 0}

    def search(*a, **k):
        calls["search"] += 1
        return [dict(SOURCE)]
    monkeypatch.setattr(rag.store, "search", search)
    monkeypatch.setattr(rag.llm, "generate", lambda system, msg: "Drink water if you are thirsty.")
    return calls


def test_question_without_a_medicine_is_not_answered_from_a_leaflet(strict, monkeypatch):
    """Catches: "can i drink water" (Ukraine) answered in violet from the Fosfo-soda leaflet."""
    monkeypatch.setattr(rag.markets, "detect", lambda market, q: [])
    res = rag.ask("can i drink water", market="ua")
    assert res["mode"] != "sourced"
    assert res["sources"] == []
    assert strict["search"] == 0  # no pointless search over every leaflet of the country


def test_question_with_a_medicine_still_searches_its_leaflet(strict, monkeypatch):
    mention = {"asked": "Фосфо-сода", "key": "фосфо-сода", "groups": [SOURCE["group"]], "url": SOURCE["url"],
               "rx": False, "main": SOURCE["group"]}
    monkeypatch.setattr(rag.markets, "detect", lambda market, q: [mention])
    rag.ask("Can I drink water with Фосфо-сода?", market="ua")
    assert strict["search"] == 1
