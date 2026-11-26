# app/db/init_db.py
import logging
from app.db.session import engine, Base

# You must import all models here so SQLAlchemy's Base.metadata registers them
# before calling create_all().
from app.db.models import Student, Phase1Baseline, Phase2Metrics, SemesterOutcome, CareerGuidance

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

def init_db() -> None:
    """
    Initializes the database schema.
    If the tables already exist, SQLAlchemy safely ignores them.
    """
    try:
        logger.info("Connecting to PostgreSQL and creating tables...")
        Base.metadata.create_all(bind=engine)
        logger.info("Success: Database schema successfully initialized.")
    except Exception as e:
        logger.error(f"Failed to initialize database: {e}")
        raise

if __name__ == "__main__":
    init_db()