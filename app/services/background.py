import dramatiq
from dramatiq.brokers.redis import RedisBroker

from app.core.config import settings
from app.database.session import SessionLocal
from app.services.ingestion import ingest_provider_listings

broker = RedisBroker(url=settings.redis_url)
dramatiq.set_broker(broker)


@dramatiq.actor
def ping_background_job(payload: str) -> str:
    return f"processed:{payload}"


@dramatiq.actor
def ingest_demo_source_job(provider_name: str | None = None) -> None:
    # Worker bu actor'u Redis kuyrugundan alip ingestion islemini API disinda calistirir.
    db = SessionLocal()
    try:
        ingest_provider_listings(db, provider_name=provider_name)
    finally:
        db.close()
