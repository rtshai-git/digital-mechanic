import pytest


@pytest.fixture(autouse=True)
def _stand_open(monkeypatch):
    """Tests of the API run without the stand login (R-11); test_stand_auth turns it on."""
    monkeypatch.setenv("STAND_AUTH", "off")
    monkeypatch.setenv("INTENT_ROUTER", "0")   # no calls to Google from tests; test_intent turns it on
