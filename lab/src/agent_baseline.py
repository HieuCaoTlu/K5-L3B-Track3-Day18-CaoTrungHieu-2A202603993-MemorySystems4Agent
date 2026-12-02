from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    acknowledge,
    answer_from_facts,
    estimate_tokens,
    extract_profile_updates,
    is_recall_request,
    merge_facts,
)
from model_provider import build_chat_model


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Agent A: chỉ nhớ trong một thread, không có `User.md`, quên khi sang thread mới."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        # Khoá theo (user, thread) để hai user trùng tên thread không thấy lịch sử của nhau.
        self.sessions: dict[str, SessionState] = {}
        self._thread_keys: dict[str, list[str]] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def _session(self, user_id: str, thread_id: str) -> SessionState:
        key = f"{user_id}\x1f{thread_id}"
        if key not in self.sessions:
            self.sessions[key] = SessionState()
            self._thread_keys.setdefault(thread_id, []).append(key)
        return self.sessions[key]

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        session = self._session(user_id, thread_id)
        result = self._reply_offline(thread_id, message, session=session)
        result["mode"] = "offline"
        return result

    def token_usage(self, thread_id: str) -> int:
        return sum(self.sessions[k].token_usage for k in self._thread_keys.get(thread_id, []))

    def prompt_token_usage(self, thread_id: str) -> int:
        return sum(self.sessions[k].prompt_tokens_processed for k in self._thread_keys.get(thread_id, []))

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _reply_offline(self, thread_id: str, message: str, session: SessionState | None = None) -> dict[str, Any]:
        if session is None:
            session = self._session("_anonymous", thread_id)
        session.messages.append({"role": "user", "content": message})
        # Prompt = toàn bộ lịch sử thread (gồm message hiện tại đúng một lần) — không nén.
        prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages)

        if is_recall_request(message):
            facts: dict[str, str] = {}
            for m in session.messages[:-1]:
                if m["role"] == "user":
                    facts = merge_facts(facts, extract_profile_updates(m["content"]))
            response = answer_from_facts(facts, message)
        else:
            response = acknowledge(extract_profile_updates(message))

        session.messages.append({"role": "assistant", "content": response})
        session.prompt_tokens_processed += prompt_tokens
        session.token_usage += estimate_tokens(message) + estimate_tokens(response)
        return {"response": response, "prompt_tokens": prompt_tokens}

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — không triển khai trong bài nộp offline."""

        raise NotImplementedError
