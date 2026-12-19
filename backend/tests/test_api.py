"""API integration tests covering missing-model behavior, validation, and real inference."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import create_app
from app.services.model_registry import LoadedModelBundle


def _make_client(tmp_path: Path, bundle: LoadedModelBundle | None = None) -> TestClient:
    settings = Settings(
        models_dir=str(tmp_path / "empty_models"),
        model_device="cpu",
        max_input_length=120,
        max_batch_size=8,
    )
    app = create_app(settings)
    client = TestClient(app)
    client.__enter__()
    if bundle is not None:
        app.state.model_registry.register_bundle(bundle)
    return client


def test_missing_model_behavior(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    try:
        health = client.get("/api/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "ok"
        assert body["model_loaded"] is False
        assert body["operational_languages"] == []

        langs = client.get("/api/languages").json()
        assert langs["operational_count"] == 0
        ta = next(item for item in langs["languages"] if item["code"] == "ta")
        assert ta["operational"] is False
        assert ta["status"] == "awaiting_model"

        info = client.get("/api/model-info").json()
        assert info["available"] is False
        assert "tamil_transformer.pt" in info["missing_artifacts"]

        ev = client.get("/api/evaluation").json()
        assert ev["available"] is False

        # Must return 503 with explicit message, NEVER fake predictions
        tl = client.post(
            "/api/transliterate",
            json={"text": "vanakkam", "target_language": "ta", "decoding_method": "beam"},
        )
        assert tl.status_code == 503
        assert "model" in tl.json()["detail"].lower()
    finally:
        client.__exit__(None, None, None)


def test_input_validation_and_unsupported_language(
    tmp_path: Path, tiny_model_bundle: LoadedModelBundle
) -> None:
    client = _make_client(tmp_path, bundle=tiny_model_bundle)
    try:
        # Empty / whitespace input
        res_empty = client.post("/api/transliterate", json={"text": "   ", "target_language": "ta"})
        assert res_empty.status_code == 422

        # Unsupported / coming soon language
        res_hi = client.post("/api/transliterate", json={"text": "namaste", "target_language": "hi"})
        assert res_hi.status_code == 422
        assert "coming soon" in res_hi.json()["detail"].lower()

        # Unknown language code
        res_xx = client.post("/api/transliterate", json={"text": "hello", "target_language": "xx"})
        assert res_xx.status_code == 422

        # Over-long input
        res_long = client.post(
            "/api/transliterate",
            json={"text": "a" * 150, "target_language": "ta"},
        )
        assert res_long.status_code == 400
    finally:
        client.__exit__(None, None, None)


def test_real_transformer_inference_and_batch(
    tmp_path: Path, tiny_model_bundle: LoadedModelBundle
) -> None:
    client = _make_client(tmp_path, bundle=tiny_model_bundle)
    try:
        health = client.get("/api/health").json()
        assert health["model_loaded"] is True
        assert health["operational_languages"] == ["ta"]

        langs = client.get("/api/languages").json()
        assert langs["operational_count"] == 1
        ta = next(item for item in langs["languages"] if item["code"] == "ta")
        assert ta["operational"] is True
        assert ta["status"] == "operational"

        info = client.get("/api/model-info").json()
        assert info["available"] is True
        assert info["total_parameters"] == tiny_model_bundle.total_parameters
        assert info["d_model"] == 32

        # Greedy and beam search execute through the actual PyTorch Transformer
        res_greedy = client.post(
            "/api/transliterate",
            json={"text": "vanakkam, epdi!", "target_language": "ta", "decoding_method": "greedy"},
        )
        assert res_greedy.status_code == 200
        g_body = res_greedy.json()
        assert g_body["decoding_method"] == "greedy"
        assert g_body["target_language"] == "ta"
        assert g_body["inference_time_ms"] >= 0.0
        # Punctuation preserved around model-decoded words
        assert "," in g_body["transliterated_text"]
        assert "!" in g_body["transliterated_text"]

        res_beam = client.post(
            "/api/transliterate",
            json={
                "text": "vanakkam",
                "target_language": "ta",
                "decoding_method": "beam",
                "beam_size": 3,
            },
        )
        assert res_beam.status_code == 200
        assert res_beam.json()["beam_size"] == 3

        res_batch = client.post(
            "/api/transliterate/batch",
            json={
                "texts": ["vanakkam", "nandri", "guru"],
                "target_language": "ta",
                "decoding_method": "greedy",
            },
        )
        assert res_batch.status_code == 200
        batch_body = res_batch.json()
        assert len(batch_body["results"]) == 3
        assert batch_body["total_inference_time_ms"] >= 0.0
    finally:
        client.__exit__(None, None, None)
