import pytest


@pytest.fixture(autouse=True)
def no_real_bedrock(monkeypatch):
    """Tests never call Bedrock, even when BEDROCK_MODEL_ID is set in the shell
    (dev-up exports it). Agent tests pass a scripted model instead."""
    from app.config import settings

    monkeypatch.setattr(settings, "bedrock_model_id", "")
    monkeypatch.setattr(settings, "bedrock_fast_model_id", "")
