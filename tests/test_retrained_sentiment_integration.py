"""Comprehensive integration and edge-case tests for the retrained DistilBERT sentiment engine."""

import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app
from app.services.tf_inference import tf_engine


def test_retrained_model_loaded_once_and_calibrated():
    assert tf_engine.is_warm is True
    assert tf_engine.model is not None
    assert tf_engine.tokenizer is not None
    assert tf_engine.model_name == "roberta-base-amazon-sst5-v3"
    assert tf_engine.model_version == "3.0.0"
    assert tf_engine.temperature > 1.0
    assert tf_engine.uncertainty_threshold == 0.6


@pytest.mark.parametrize(
    "text,expected",
    [
        ("This product exceeded all my expectations, works flawlessly and feels super premium!", "POSITIVE"),
        ("Absolutely terrible experience, broke on the first day and support ignored me.", "NEGATIVE"),
        ("It is an average product, works okay for basic daily use, nothing special.", "NEUTRAL"),
        ("Worst purchase of my life! Complete garbage, total waste of money, do not buy!", "NEGATIVE"),
        ("Phenomenal craftsmanship and brilliant performance! Best purchase I have made all year!", "POSITIVE"),
        ("The product is not good at all and never worked properly.", "NEGATIVE"),
    ],
)
def test_sentiment_engine_core_and_edge_cases(text, expected):
    res = tf_engine.predict_single(text)
    assert res["sentiment"] == expected, f"Expected {expected} for '{text}', got {res}"
    probs = res["probabilities"]
    for key in ("POSITIVE", "NEUTRAL", "NEGATIVE", "positive", "neutral", "negative"):
        assert key in probs
        assert 0.0 <= probs[key] <= 1.0
    total_prob = probs["POSITIVE"] + probs["NEUTRAL"] + probs["NEGATIVE"]
    assert abs(total_prob - 1.0) < 0.02
    assert 0.0 <= res["confidence"] <= 1.0
    assert isinstance(res["is_uncertain"], bool)


def test_sentiment_mixed_and_very_long_review():
    mixed = "The battery life is great, however the screen flickers constantly and the hinge feels loose."
    res_mixed = tf_engine.predict_single(mixed)
    assert res_mixed["sentiment"] in {"NEGATIVE", "NEUTRAL", "POSITIVE"}
    assert "is_uncertain" in res_mixed

    long_review = " ".join(["The build quality is solid and reliable."] * 80)
    res_long = tf_engine.predict_single(long_review)
    assert res_long["sentiment"] == "POSITIVE"
    assert res_long["confidence"] > 0.5


def test_sentiment_batch_consistency():
    texts = [
        "Fantastic device, love it!",
        "Completely broken and useless.",
        "Okay for the price, nothing extraordinary.",
    ]
    batch_res = tf_engine.predict_batch(texts)
    assert len(batch_res) == 3
    assert batch_res[0]["sentiment"] == "POSITIVE"
    assert batch_res[1]["sentiment"] == "NEGATIVE"
    assert batch_res[2]["sentiment"] == "NEUTRAL"


@pytest.mark.asyncio
async def test_fastapi_predict_and_other_engines_unbroken():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # Register & login
        reg_payload = {
            "email": "retrain_tester@example.com",
            "password": "TestPassword123!",
            "full_name": "Retrain Tester",
        }
        await client.post("/api/v1/auth/register", json=reg_payload)
        login_res = await client.post(
            "/api/v1/auth/login",
            data={"username": "retrain_tester@example.com", "password": "TestPassword123!"},
        )
        assert login_res.status_code == 200
        token = login_res.json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}

        # 1. Valid positive prediction
        r_pos = await client.post("/api/v1/predict", json={"text": "Amazing quality and fast delivery!"}, headers=headers)
        assert r_pos.status_code == 200
        d_pos = r_pos.json()
        assert d_pos["sentiment"] == "POSITIVE"
        assert set(d_pos["probabilities"].keys()) == {"POSITIVE", "NEUTRAL", "NEGATIVE"}
        assert "is_uncertain" in d_pos
        assert "uncertainty_threshold" in d_pos

        # 2. Empty / whitespace-only input -> 400 or 422
        r_empty = await client.post("/api/v1/predict", json={"text": ""}, headers=headers)
        assert r_empty.status_code == 422
        r_ws = await client.post("/api/v1/predict", json={"text": "   \t\n  "}, headers=headers)
        assert r_ws.status_code == 400

        # 3. Invalid request payload -> 422
        r_inv = await client.post("/api/v1/predict", json={"wrong_field": "hello"}, headers=headers)
        assert r_inv.status_code == 422

        # 4. Health endpoint reports model loaded
        r_health = await client.get("/api/v1/health")
        assert r_health.status_code == 200
        assert r_health.json()["model_loaded"] is True

        # 5. Verify ABSA, Emotion, and Topics endpoints remain unbroken
        r_absa = await client.post(
            "/api/v1/absa/analyze",
            json={"text": "The battery life is awesome but the trackpad is terrible."},
            headers=headers,
        )
        assert r_absa.status_code == 200

        r_emo = await client.post(
            "/api/v1/emotion/analyze",
            json={"text": "I am so grateful and happy with this purchase!"},
            headers=headers,
        )
        assert r_emo.status_code == 200

        r_top = await client.get("/api/v1/topics", headers=headers)
        assert r_top.status_code == 200
