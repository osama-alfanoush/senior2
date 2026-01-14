from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from config import settings
from .base import Base  # Import Base from base.py


engine = create_engine(settings.postgres_url)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
