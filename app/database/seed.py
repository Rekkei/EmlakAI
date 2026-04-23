from sqlalchemy.orm import Session

from app.database.session import SessionLocal


def get_seed_sample_payloads(limit: int | None = None) -> list[dict]:
    # Mock/seed veri kaldirildi. Geriye donuk uyumluluk icin bos liste donulur.
    return []


def seed_listings_if_empty(db: Session) -> None:
    # Mock/seed veri kaldirildi. Fonksiyon bilerek no-op.
    return


def run_seed_command() -> None:
    # Komut korunur; ancak seed verisi eklenmez.
    db = SessionLocal()
    try:
        seed_listings_if_empty(db)
    finally:
        db.close()


if __name__ == "__main__":
    run_seed_command()
