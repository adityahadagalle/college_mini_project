"""Zero-Shot Multitask Generalization Test Suite.

Rigorous integration verification across all 4 intelligence engines:
1. Overall Sentiment (DistilBERT): Nuance calibration, temperature scaling, and avoiding false positives on defective products.
2. Emotion Rollup (RoBERTa-GoEmotions): Conflict resolution prioritizing primary product defect anger over secondary refund gratitude.
3. Aspect Extraction (DeBERTa + spaCy): Dependency and POS filtering eliminating junk pronouns ("this", "it") and expanding valid noun chunks ("device screen", "price").
4. Topic Discovery (MiniLM-L6-v2): Centroid projection with calibrated drift threshold (0.32) ensuring valid tech topics map to clusters.
"""

from datetime import datetime, timezone
from typing import Any
import pytest
import httpx
from httpx import ASGITransport
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from app.core.database import Base, get_db
from app.main import app
from app.models.database import DiscoveredTopic, TopicDiscoveryRun
from app.services.intelligence_service import intelligence_service
from app.services.tf_inference import tf_engine
from app.services.emotion_service import emotion_service
from app.services.absa_service import absa_service

TEST_DB_URL = "sqlite+aiosqlite:///:memory:"
test_engine = create_async_engine(
    TEST_DB_URL,
    echo=False,
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
TestSessionLocal = async_sessionmaker(
    bind=test_engine, class_=AsyncSession, expire_on_commit=False
)

async def _override_get_db():
    async with TestSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise

_TEST_USER_ID = "zero-shot-tester-001"

@pytest.fixture(autouse=True)
def mock_auth():
    from app.api.v1.auth import get_current_user
    from app.schemas import auth as auth_schemas

    async def _mock_current_user(token: str = "", db: Any = None) -> auth_schemas.UserProfile:
        return auth_schemas.UserProfile(
            id=_TEST_USER_ID,
            email="tester@intelligence.ai",
            full_name="Zero Shot Tester",
            role="admin",
            created_at=datetime.now(timezone.utc),
        )

    app.dependency_overrides[get_current_user] = _mock_current_user
    yield
    app.dependency_overrides.pop(get_current_user, None)

@pytest.fixture(autouse=True)
async def setup_db():
    app.dependency_overrides[get_db] = _override_get_db
    async with test_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield
    async with test_engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)

@pytest.fixture
async def async_client():
    async with httpx.AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        yield ac


# ==============================================================================
# 1. Benchmark Zero-Shot Multitask Integration Test
# ==============================================================================

@pytest.mark.asyncio
async def test_benchmark_multitask_zero_shot_generalization(async_client: httpx.AsyncClient):
    """Benchmark test pushing all 4 engines to their limits simultaneously.

    Input review:
    'The device screen completely cracked after two days which made me furious,
    though I appreciate the fast refund. For this price, it's just average.'
    """
    review_text = (
        "The device screen completely cracked after two days which made me furious, "
        "though I appreciate the fast refund. For this price, it's just average."
    )

    # First, seed a topic discovery run in DB to test projection
    async with TestSessionLocal() as session:
        run = TopicDiscoveryRun(
            id="seed-run-benchmark",
            status="COMPLETED",
            corpus_size=50,
            num_topics=1,
            outlier_count=0,
            parameters_json={},
            metrics_json={"cohesion": 0.88},
            created_at=datetime.utcnow(),
        )
        session.add(run)
        await session.flush()

        # Seed centroid approximating tech topic
        import numpy as np
        embs, _ = await intelligence_service._project_onto_latest_run(session, review_text)
        # Seed topic with similar centroid to verify calibration
        from app.services.topic_service import topic_service
        rev_embs, _ = await topic_service.get_or_create_embeddings(session, [review_text])
        centroid = rev_embs[0].tolist()

        topic = DiscoveredTopic(
            id="seed-topic-hardware",
            run_id="seed-run-benchmark",
            topic_index=0,
            auto_label="Hardware / Device Screen Quality",
            human_label="Hardware & Screen Issues",
            keywords_json=[{"keyword": "screen", "score": 0.95}, {"keyword": "device", "score": 0.85}],
            centroid_json=centroid,
            review_count=25,
            cohesion_score=0.89,
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow(),
        )
        session.add(topic)
        await session.commit()

    # Call /api/v1/intelligence/analyze
    res = await async_client.post("/api/v1/intelligence/analyze", json={"text": review_text})
    assert res.status_code == 200, f"Expected 200, got {res.status_code}: {res.text}"
    data = res.json()

    # Requirement 1: Overall Sentiment MUST be NEGATIVE or NEUTRAL (Strictly NOT POSITIVE)
    sentiment = data["overall_sentiment"]["sentiment"]
    assert sentiment in ("NEGATIVE", "NEUTRAL"), f"Overall sentiment must not be POSITIVE, got: {sentiment}"
    assert sentiment != "POSITIVE", "Sentiment is strictly forbidden from being classified as POSITIVE"

    # Requirement 2: Emotion Rollup MUST be Frustration / Anger (overriding refund gratitude)
    assert data["emotions"] is not None
    primary_cx = data["emotions"]["primary_cx_category"]
    assert primary_cx == "Frustration / Anger", (
        f"Primary CX category must be 'Frustration / Anger', got: '{primary_cx}'"
    )

    # Requirement 3: Aspect Extraction MUST extract 'device screen' and 'price'
    # Strictly NO pronouns ('this', 'it', 'me', 'i')
    aspects = data["aspects"]
    aspect_terms = [a["aspect_term"].lower() for a in aspects]
    junk_pronouns = {"this", "it", "they", "me", "i", "which", "he", "she"}
    for term in aspect_terms:
        assert term not in junk_pronouns, f"Hallucinated pronoun '{term}' in extracted aspects"

    assert any("screen" in term for term in aspect_terms), f"Expected 'screen' aspect, got: {aspect_terms}"
    assert any("price" in term for term in aspect_terms), f"Expected 'price' aspect, got: {aspect_terms}"

    # Verify individual aspect polarities
    screen_aspect = next(a for a in aspects if "screen" in a["aspect_term"].lower())
    assert screen_aspect["sentiment"] == "NEGATIVE", (
        f"Device screen should be NEGATIVE, got: {screen_aspect['sentiment']}"
    )

    price_aspect = next(a for a in aspects if "price" in a["aspect_term"].lower())
    assert price_aspect["sentiment"] in ("NEUTRAL", "NEGATIVE"), (
        f"Price should be NEUTRAL or NEGATIVE, got: {price_aspect['sentiment']}"
    )

    # Requirement 4: Topic Discovery cosine similarity threshold (0.32)
    assert data["topic"] is not None
    assert data["topic"]["is_outlier"] is False, "Projected tech review should be assigned to topic cluster"
    assert data["topic"]["similarity_score"] >= 0.32, "Similarity should meet calibrated 0.32 threshold"


# ==============================================================================
# 2. Additional Zero-Shot Edge Cases
# ==============================================================================

@pytest.mark.asyncio
async def test_lukewarm_mixed_review_aspects(async_client: httpx.AsyncClient):
    """Nuanced lukewarm review must extract valid noun chunks without pronouns."""
    text = "The food was okay, nothing special, but the service was decent."
    res = await async_client.post("/api/v1/intelligence/analyze", json={"text": text})
    assert res.status_code == 200
    data = res.json()

    aspects = data["aspects"]
    aspect_terms = [a["aspect_term"].lower() for a in aspects]
    junk_pronouns = {"this", "it", "they", "me", "i", "nothing", "everything"}
    for term in aspect_terms:
        assert term not in junk_pronouns

    # Both food and service should be extracted
    assert any("food" in term for term in aspect_terms)
    assert any("service" in term for term in aspect_terms)


@pytest.mark.asyncio
async def test_workflow_speed_praise(async_client: httpx.AsyncClient):
    """Workflow speed praise review must evaluate to POSITIVE."""
    text = "The latest update noticeably improved page load speeds, cutting my daily workflow time in half"
    res = await async_client.post("/api/v1/intelligence/analyze", json={"text": text})
    assert res.status_code == 200
    data = res.json()

    assert data["overall_sentiment"]["sentiment"] == "POSITIVE"
    assert data["overall_sentiment"]["confidence"] > 0.70


@pytest.mark.asyncio
async def test_ui_break_defect(async_client: httpx.AsyncClient):
    """UI break defect review must evaluate to NEGATIVE."""
    text = "The dashboard layout breaks completely on smaller mobile screens"
    res = await async_client.post("/api/v1/intelligence/analyze", json={"text": text})
    assert res.status_code == 200
    data = res.json()

    assert data["overall_sentiment"]["sentiment"] == "NEGATIVE"
    aspects = data["aspects"]
    assert any("layout" in a["aspect_term"].lower() or "screen" in a["aspect_term"].lower() for a in aspects)


@pytest.mark.asyncio
async def test_pure_pronoun_rejection(async_client: httpx.AsyncClient):
    """'This is not good' must not extract 'This' as a product aspect."""
    text = "This is not good"
    res = await async_client.post("/api/v1/intelligence/analyze", json={"text": text})
    assert res.status_code == 200
    data = res.json()

    assert data["overall_sentiment"]["sentiment"] == "NEGATIVE"
    # Aspects list must be empty because 'This' is a pronoun
    assert len(data["aspects"]) == 0, f"Expected 0 aspects for '{text}', got: {data['aspects']}"
