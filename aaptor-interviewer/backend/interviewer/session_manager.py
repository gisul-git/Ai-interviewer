import uuid
from datetime import datetime
from typing import Any

from core.config import settings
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
        if not settings.REQUIRE_MONGODB:
            return self._save_memory_session(session)
        try:
            sessions_collection = get_sessions_collection()
            document = session.model_dump(by_alias=True, mode="json", exclude_none=True)
            await sessions_collection.insert_one(document)
        except Exception:
            return self._save_memory_session(session)
        return self._save_memory_session(session)

    async def get_session(self, session_id: str) -> SessionState | None:
        if not settings.REQUIRE_MONGODB:
            return self._memory_sessions.get(session_id)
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

        if not settings.REQUIRE_MONGODB:
            return updated_session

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

    async def replace_questions(
        self, session_id: str, questions: list[Question]
    ) -> SessionState:
        existing_session = await self.get_session(session_id)
        if not existing_session:
            raise ValueError(f"Session not found: {session_id}")

        updated_at = datetime.utcnow()
        updated_session = existing_session.model_copy(
            update={"questions": questions, "updated_at": updated_at}
        )
        self._save_memory_session(updated_session)

        if not settings.REQUIRE_MONGODB:
            return updated_session

        try:
            sessions_collection = get_sessions_collection()
            await sessions_collection.update_one(
                {"session_id": session_id},
                {
                    "$set": {
                        "questions": [
                            question.model_dump(mode="json")
                            for question in questions
                        ],
                        "updated_at": updated_at,
                    }
                },
            )
        except Exception:
            return updated_session

        return updated_session

    async def set_current_question_index(
        self, session_id: str, current_question_index: int
    ) -> SessionState:
        existing_session = await self.get_session(session_id)
        if not existing_session:
            raise ValueError(f"Session not found: {session_id}")

        updated_at = datetime.utcnow()
        updated_session = existing_session.model_copy(
            update={
                "current_question_index": current_question_index,
                "updated_at": updated_at,
            }
        )
        self._save_memory_session(updated_session)

        if not settings.REQUIRE_MONGODB:
            return updated_session

        try:
            sessions_collection = get_sessions_collection()
            await sessions_collection.update_one(
                {"session_id": session_id},
                {
                    "$set": {
                        "current_question_index": current_question_index,
                        "updated_at": updated_at,
                    }
                },
            )
        except Exception:
            return updated_session

        return updated_session

    async def set_interview_progress(
        self,
        session_id: str,
        current_question_index: int,
        follow_up_attempts: dict[str, int],
    ) -> SessionState:
        existing_session = await self.get_session(session_id)
        if not existing_session:
            raise ValueError(f"Session not found: {session_id}")

        updated_at = datetime.utcnow()
        updated_session = existing_session.model_copy(
            update={
                "current_question_index": current_question_index,
                "follow_up_attempts": follow_up_attempts,
                "updated_at": updated_at,
            }
        )
        self._save_memory_session(updated_session)

        if not settings.REQUIRE_MONGODB:
            return updated_session

        try:
            sessions_collection = get_sessions_collection()
            await sessions_collection.update_one(
                {"session_id": session_id},
                {
                    "$set": {
                        "current_question_index": current_question_index,
                        "follow_up_attempts": follow_up_attempts,
                        "updated_at": updated_at,
                    }
                },
            )
        except Exception:
            return updated_session

        return updated_session

    async def update_interview_intelligence(
        self,
        session_id: str,
        *,
        answers_summary: str | None = None,
        answer_penalties: list[float] | None = None,
        flags_per_question: list[dict] | None = None,
        question_state: dict | None = None,
        manipulation_patterns_detected: list[str] | None = None,
        depth_per_topic: dict[str, int | str] | None = None,
        question_bank: dict | None = None,
        refused_count: int | None = None,
        confidential_claims: int | None = None,
        dont_know_count: int | None = None,
        distress_shown: bool | None = None,
        unanswered_questions: list[str] | None = None,
        refused_questions: list[str] | None = None,
        confidential_questions: list[str] | None = None,
    ) -> SessionState:
        existing_session = await self.get_session(session_id)
        if not existing_session:
            raise ValueError(f"Session not found: {session_id}")

        updated_at = datetime.utcnow()
        update_data: dict[str, Any] = {"updated_at": updated_at}
        optional_updates = {
            "answers_summary": answers_summary,
            "answer_penalties": answer_penalties,
            "flags_per_question": flags_per_question,
            "question_state": question_state,
            "manipulation_patterns_detected": manipulation_patterns_detected,
            "depth_per_topic": depth_per_topic,
            "question_bank": question_bank,
            "refused_count": refused_count,
            "confidential_claims": confidential_claims,
            "dont_know_count": dont_know_count,
            "distress_shown": distress_shown,
            "unanswered_questions": unanswered_questions,
            "refused_questions": refused_questions,
            "confidential_questions": confidential_questions,
        }
        for key, value in optional_updates.items():
            if value is not None:
                update_data[key] = value

        updated_session = existing_session.model_copy(update=update_data)
        self._save_memory_session(updated_session)

        if not settings.REQUIRE_MONGODB:
            return updated_session

        try:
            sessions_collection = get_sessions_collection()
            await sessions_collection.update_one(
                {"session_id": session_id},
                {"$set": update_data},
            )
        except Exception:
            return updated_session

        return updated_session

    async def record_answer_flag(self, session_id: str, flag_name: str) -> None:
        session = await self.get_session(session_id)
        if not session:
            raise ValueError(f"Session not found: {session_id}")

        patterns = list(session.manipulation_patterns_detected)
        if flag_name not in patterns:
            patterns.append(flag_name)
            await self.update_interview_intelligence(
                session_id,
                manipulation_patterns_detected=patterns,
            )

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
        if not settings.REQUIRE_MONGODB:
            return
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
        if not settings.REQUIRE_MONGODB:
            return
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
