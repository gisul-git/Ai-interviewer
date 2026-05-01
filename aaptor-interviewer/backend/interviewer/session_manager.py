import uuid
from datetime import datetime
from typing import Any

from core.database import get_sessions_collection
from models.schemas import InterviewConfig, Question, SessionState, Turn


class SessionManager:
    def __init__(self) -> None:
        self._memory_sessions: dict[str, SessionState] = {}

    def _save_memory_session(self, session: SessionState) -> SessionState:
        self._memory_sessions[session.session_id] = session
        return session

    async def create_session(
        self, config: InterviewConfig, questions: list[Question]
    ) -> SessionState:
        session_id = str(uuid.uuid4())
        session = SessionState(
            session_id=session_id,
            config=config,
            questions=questions,
            status="not_started",
        )
        try:
            sessions_collection = get_sessions_collection()
            document = session.model_dump(by_alias=True, mode="json", exclude_none=True)
            await sessions_collection.insert_one(document)
        except Exception:
            return self._save_memory_session(session)
        return self._save_memory_session(session)

    async def get_session(self, session_id: str) -> SessionState | None:
        try:
            sessions_collection = get_sessions_collection()
            document = await sessions_collection.find_one({"session_id": session_id})
        except Exception:
            return self._memory_sessions.get(session_id)
        if not document:
            return self._memory_sessions.get(session_id)
        if "_id" in document and document["_id"] is not None:
            document["_id"] = str(document["_id"])
        return self._save_memory_session(SessionState(**document))

    async def add_turn(self, session_id: str, role: str, text: str) -> SessionState:
        turn = Turn(role=role, text=text)
        existing_session = await self.get_session(session_id)
        if not existing_session:
            raise ValueError(f"Session not found: {session_id}")

        set_data: dict[str, Any] = {"updated_at": datetime.utcnow()}
        if existing_session.status == "not_started":
            set_data["status"] = "in_progress"

        updated_session = existing_session.model_copy(
            update={
                "turns": [*existing_session.turns, turn],
                "status": set_data.get("status", existing_session.status),
                "updated_at": set_data["updated_at"],
            }
        )
        self._save_memory_session(updated_session)

        try:
            sessions_collection = get_sessions_collection()
            await sessions_collection.update_one(
                {"session_id": session_id},
                {
                    "$push": {"turns": turn.model_dump(mode="json")},
                    "$set": set_data,
                },
            )
        except Exception:
            return updated_session

        return updated_session

    async def get_conversation_history(self, session_id: str) -> list[dict]:
        session = await self.get_session(session_id)
        if not session:
            return []

        history = []
        for turn in session.turns:
            mapped_role = "assistant" if turn.role == "interviewer" else "user"
            history.append({"role": mapped_role, "content": turn.text})
        return history

    async def mark_complete(self, session_id: str) -> None:
        updated_at = datetime.utcnow()
        if session_id in self._memory_sessions:
            self._save_memory_session(
                self._memory_sessions[session_id].model_copy(
                    update={"status": "completed", "updated_at": updated_at}
                )
            )
        try:
            sessions_collection = get_sessions_collection()
            await sessions_collection.update_one(
                {"session_id": session_id},
                {"$set": {"status": "completed", "updated_at": updated_at}},
            )
        except Exception:
            return

    async def save_score(
        self, session_id: str, question_id: int, score_data: dict
    ) -> None:
        updated_at = datetime.utcnow()
        if session_id in self._memory_sessions:
            session = self._memory_sessions[session_id]
            scores = {**session.scores, str(question_id): score_data}
            self._save_memory_session(
                session.model_copy(update={"scores": scores, "updated_at": updated_at})
            )
        try:
            sessions_collection = get_sessions_collection()
            await sessions_collection.update_one(
                {"session_id": session_id},
                {
                    "$set": {
                        f"scores.{question_id}": score_data,
                        "updated_at": updated_at,
                    }
                },
            )
        except Exception:
            return

    async def is_complete(self, session_id: str) -> bool:
        session = await self.get_session(session_id)
        return bool(session and session.status == "completed")


session_manager = SessionManager()
