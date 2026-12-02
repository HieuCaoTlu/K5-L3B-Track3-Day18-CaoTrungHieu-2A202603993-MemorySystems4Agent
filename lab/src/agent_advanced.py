from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    acknowledge,
    answer_from_facts,
    estimate_tokens,
    extract_profile_updates,
    is_recall_request,
)
from model_provider import build_chat_model


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B: 3 lớp memory — recent messages trong thread, `User.md` bền vững, compact summary."""

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        # thread_id công khai -> các khoá nội bộ (user, thread) trong compact memory.
        self._thread_keys: dict[str, list[str]] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def _key(self, user_id: str, thread_id: str) -> str:
        key = f"{user_id}\x1f{thread_id}"
        keys = self._thread_keys.setdefault(thread_id, [])
        if key not in keys:
            keys.append(key)
        return key

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        result = self._reply_offline(user_id, thread_id, message)
        result["mode"] = "offline"
        return result

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return sum(self.compact_memory.compaction_count(k) for k in self._thread_keys.get(thread_id, []))

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        key = self._key(user_id, thread_id)
        # 1-2. Trích fact ổn định và ghi vào User.md (correction ghi đè, câu hỏi/nhiễu bị bỏ).
        updates = extract_profile_updates(message)
        self.profile_store.upsert_facts(user_id, updates)
        # 3. Append user message vào compact memory (có thể kích hoạt compact).
        self.compact_memory.append(key, "user", message)
        # 4. Đo prompt: profile + summary + recent (recent đã gồm message hiện tại).
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, key)
        # 5. Sinh response từ hồ sơ bền vững.
        response = self._offline_response(user_id, key, message, updates=updates)
        # 6. Append assistant và cộng counter.
        self.compact_memory.append(key, "assistant", response)
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens
        self.thread_tokens[thread_id] = (
            self.thread_tokens.get(thread_id, 0) + estimate_tokens(message) + estimate_tokens(response)
        )
        return {
            "response": response,
            "prompt_tokens": prompt_tokens,
            "memory_path": str(self.profile_store.path_for(user_id)),
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        context = self.compact_memory.context(thread_id)
        total = estimate_tokens(self.profile_store.read_text(user_id))
        total += estimate_tokens(str(context["summary"]))
        total += sum(estimate_tokens(m["content"]) for m in context["messages"])  # type: ignore[union-attr]
        return total

    def _offline_response(self, user_id: str, thread_id: str, message: str, updates: dict[str, str] | None = None) -> str:
        if is_recall_request(message):
            return answer_from_facts(self.profile_store.facts(user_id), message)
        return acknowledge(updates if updates is not None else extract_profile_updates(message))

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — không triển khai trong bài nộp offline."""

        raise NotImplementedError
