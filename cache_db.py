import os
import logging
import asyncpg
from typing import Optional, Tuple
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)

POSTGRES_URL = os.getenv("POSTGRES_URL", "postgresql://omnivoice:omnivoice@cache-db:5432/omnivoice_cache")

class CacheDB:
    def __init__(self):
        self.pool = None

    async def connect(self):
        """Initialize database connection pool and create tables if not exists."""
        try:
            self.pool = await asyncpg.create_pool(POSTGRES_URL, min_size=1, max_size=10)
            async with self.pool.acquire() as conn:
                await conn.execute("""
                    CREATE TABLE IF NOT EXISTS audio_cache (
                        cache_key TEXT PRIMARY KEY,
                        language TEXT,
                        text_content TEXT NOT NULL,
                        minio_url TEXT NOT NULL,
                        created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP
                    );
                """)
                # Add audio_data column if it doesn't exist (for Dual Caching)
                await conn.execute("""
                    ALTER TABLE audio_cache ADD COLUMN IF NOT EXISTS audio_data BYTEA;
                """)
            logger.info("✅ PostgreSQL Cache DB initialized successfully.")
        except Exception as e:
            logger.error(f"❌ Failed to initialize Cache DB: {e}")

    async def close(self):
        """Close connection pool."""
        if self.pool:
            await self.pool.close()

    async def get_cache(self, cache_key: str) -> Tuple[Optional[str], Optional[bytes]]:
        """
        Check if cache_key exists in cache.
        Returns (MinIO URL, Audio Bytes) if found, otherwise (None, None).
        """
        if not self.pool:
            return None, None
            
        try:
            async with self.pool.acquire() as conn:
                row = await conn.fetchrow(
                    "SELECT minio_url, audio_data FROM audio_cache WHERE cache_key = $1",
                    cache_key
                )
                if row:
                    return row["minio_url"], row.get("audio_data")
        except Exception as e:
            logger.error(f"Error reading from Cache DB: {e}")
        return None, None

    async def set_cache(self, cache_key: str, language: Optional[str], text: str, minio_url: str, audio_data: Optional[bytes] = None):
        """
        Save the cache_key, language, original text, MinIO URL and raw audio data to the cache.
        """
        if not self.pool:
            return
            
        try:
            async with self.pool.acquire() as conn:
                await conn.execute(
                    """
                    INSERT INTO audio_cache (cache_key, language, text_content, minio_url, audio_data)
                    VALUES ($1, $2, $3, $4, $5)
                    ON CONFLICT (cache_key) DO UPDATE 
                    SET language = EXCLUDED.language, minio_url = EXCLUDED.minio_url, audio_data = EXCLUDED.audio_data, created_at = CURRENT_TIMESTAMP
                    """,
                    cache_key, language, text, minio_url, audio_data
                )
        except Exception as e:
            logger.error(f"Error writing to Cache DB: {e}")

    async def search_cache(self, language: Optional[str] = None, text: Optional[str] = None):
        """
        Search cache by exact language and exact text match.
        Returns a list of matching records.
        """
        if not self.pool:
            return []
            
        try:
            conditions = []
            values = []
            if language:
                values.append(language)
                conditions.append(f"language = ${len(values)}")
            if text:
                values.append(text)
                conditions.append(f"text_content = ${len(values)}")
                
            where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
            query = f"SELECT cache_key, language, text_content, minio_url, created_at FROM audio_cache {where_clause} ORDER BY created_at DESC"
            
            async with self.pool.acquire() as conn:
                rows = await conn.fetch(query, *values)
                return [dict(row) for row in rows]
        except Exception as e:
            logger.error(f"Error searching Cache DB: {e}")
        return []

    async def is_empty(self) -> bool:
        """Check if the audio_cache table is entirely empty."""
        if not self.pool:
            return True
        try:
            async with self.pool.acquire() as conn:
                row = await conn.fetchrow("SELECT 1 FROM audio_cache LIMIT 1")
                return row is None
        except Exception as e:
            logger.error(f"Error checking if Cache DB is empty: {e}")
            return True

    async def get_all_keys(self) -> set[str]:
        """Get all cache_keys currently in the database."""
        if not self.pool:
            return set()
        try:
            async with self.pool.acquire() as conn:
                rows = await conn.fetch("SELECT cache_key FROM audio_cache")
                return {row["cache_key"] for row in rows}
        except Exception as e:
            logger.error(f"Error fetching all keys from Cache DB: {e}")
            return set()

# Global instance
cache_db = CacheDB()
