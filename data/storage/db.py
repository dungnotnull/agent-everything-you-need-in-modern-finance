"""
MEYNIMF Time-Series, Vector, and Cache Storage Layer.
Tightly integrates TimescaleDB, pgvector, and Redis cache.
"""

import contextlib
import json
from collections.abc import Generator
from typing import Any

import redis
from sqlalchemy import Column, DateTime, Float, Index, Integer, String, Text, create_engine
from sqlalchemy.orm import Session, declarative_base, sessionmaker

try:
    from pgvector.sqlalchemy import Vector
except ImportError:
    # Dynamic fallback when pgvector is not installed (e.g. testing)
    from sqlalchemy.types import UserDefinedType
    class Vector(UserDefinedType):  # type: ignore
        def __init__(self, dim: int):
            self.dim = dim
        def get_col_spec(self, **kw: Any) -> str:
            return f"VECTOR({self.dim})"

# SQLAlchemy Base
Base = declarative_base()

# 1. TimescaleDB Models
class FinancialTick(Base):
    """Stores high-frequency price tick data on a TimescaleDB hypertable."""
    __tablename__ = "financial_ticks"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    symbol = Column(String(20), nullable=False, primary_key=True)  # Composite key for partitioning
    timestamp = Column(DateTime(timezone=True), nullable=False, primary_key=True)
    price = Column(Float, nullable=False)
    volume = Column(Float, nullable=False)

    __table_args__ = (
        Index("idx_ticks_symbol_timestamp", "symbol", "timestamp"),
    )


class ResearchPaperEmbedding(Base):
    """Stores parsed academic papers and their pgvector semantic embeddings."""
    __tablename__ = "research_paper_embeddings"

    id = Column(Integer, primary_key=True, autoincrement=True)
    doi = Column(String(100), unique=True, nullable=True)
    title = Column(String(500), nullable=False)
    authors = Column(String(500), nullable=True)
    year = Column(Integer, nullable=True)
    text_chunk = Column(Text, nullable=False)
    embedding = Column(Vector(1536), nullable=False)  # standard size for text-embedding-3-small


# 2. Database Connection Manager
class StorageManager:
    def __init__(self, db_url: str = "postgresql://meynimf_user:meynimf_secure_pass@localhost:5432/meynimf_db", redis_url: str = "redis://localhost:6379/0"):
        self.engine = create_engine(db_url)
        self.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=self.engine)
        self.redis_client = redis.from_url(redis_url, decode_responses=True)

    def init_databases(self) -> None:
        """Initializes database tables and registers pgvector and timescaledb extensions."""
        # Standard table creation
        with self.engine.connect() as conn:
            # Create extensions inside try-except to handle cases without superuser privileges during tests
            try:
                conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")
                conn.execute("CREATE EXTENSION IF NOT EXISTS timescaledb CASCADE;")
            except Exception:
                pass
        Base.metadata.create_all(bind=self.engine)
        
        # Turn financial_ticks into a hypertable if timescaledb is available
        with self.engine.connect() as conn, contextlib.suppress(Exception):
            conn.execute(
                "SELECT create_hypertable('financial_ticks', 'timestamp', if_not_exists => TRUE);"
            )

    def get_session(self) -> Generator[Session, None, None]:
        session = self.SessionLocal()
        try:
            yield session
        finally:
            session.close()

    # 3. Redis Cache Interface
    def cache_set(self, key: str, value: Any, expire_seconds: int = 300) -> None:
        """Saves values into Redis serialized in JSON format."""
        with contextlib.suppress(redis.RedisError, TypeError):
            self.redis_client.setex(key, expire_seconds, json.dumps(value))

    def cache_get(self, key: str) -> Any | None:
        """Retrieves cached JSON elements from Redis."""
        try:
            data = self.redis_client.get(key)
            return json.loads(data) if data else None
        except (redis.RedisError, json.JSONDecodeError):
            return None
