import asyncio
import logging

from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorCollection, AsyncIOMotorDatabase

from core.config import settings


logger = logging.getLogger(__name__)
_client: AsyncIOMotorClient | None = None
_db: AsyncIOMotorDatabase | None = None
_client_loop_id: int | None = None
_mongo_disabled_reason: str | None = None


def _ensure_client() -> AsyncIOMotorClient:
    global _client, _db, _client_loop_id
    if _mongo_disabled_reason is not None:
        raise RuntimeError(f"MongoDB is unavailable: {_mongo_disabled_reason}")

    loop_id = id(asyncio.get_running_loop())

    if _client is None or _client_loop_id != loop_id:
        if _client is not None:
            _client.close()
        _client = AsyncIOMotorClient(
            settings.MONGODB_URL,
            serverSelectionTimeoutMS=settings.MONGODB_SERVER_SELECTION_TIMEOUT_MS,
        )
        _db = _client[settings.DATABASE_NAME]
        _client_loop_id = loop_id

    return _client


def get_database() -> AsyncIOMotorDatabase:
    _ensure_client()
    assert _db is not None
    return _db


def get_sessions_collection() -> AsyncIOMotorCollection:
    return get_database()["sessions"]


def get_interview_configs_collection() -> AsyncIOMotorCollection:
    return get_database()["interview_configs"]


def get_questions_collection() -> AsyncIOMotorCollection:
    return get_database()["questions"]


async def connect_to_mongo() -> None:
    global _mongo_disabled_reason
    try:
        client = _ensure_client()
        await client.admin.command("ping")
    except Exception as error:
        _mongo_disabled_reason = str(error)
        if settings.REQUIRE_MONGODB:
            raise
        logger.warning("MongoDB unavailable; using in-memory sessions: %s", error)
        return
    print("MongoDB connected")


async def close_mongo_connection() -> None:
    global _client, _db, _client_loop_id
    if _client is not None:
        _client.close()
    _client = None
    _db = None
    _client_loop_id = None
