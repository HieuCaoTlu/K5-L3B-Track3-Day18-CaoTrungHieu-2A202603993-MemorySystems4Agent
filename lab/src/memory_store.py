from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

# Field dạng danh sách: giữ vài ghi chú gần nhất thay vì ghi đè hoàn toàn.
LIST_FIELDS = {"response_style", "interests"}
LIST_FIELD_LIMIT = 3
LIST_SEPARATOR = " | "


def estimate_tokens(text: str) -> int:
    """Ước lượng token đơn giản, xác định: ~4 ký tự / token, 0 cho chuỗi rỗng."""

    stripped = (text or "").strip()
    if not stripped:
        return 0
    return max(1, math.ceil(len(stripped) / 4))


# ---------------------------------------------------------------------------
# Persistent profile: User.md
# ---------------------------------------------------------------------------

_SAFE_ID = re.compile(r"[^A-Za-z0-9_-]")


@dataclass
class UserProfileStore:
    """Persistent storage for `User.md` — mỗi user một file `<root>/<slug>/User.md`."""

    root_dir: Path

    def __post_init__(self) -> None:
        self.root_dir = Path(self.root_dir)

    def path_for(self, user_id: str) -> Path:
        raw = (user_id or "").strip()
        if not raw:
            raise ValueError("user_id must not be empty")
        slug = _SAFE_ID.sub("_", raw).strip("_")
        if slug != raw or not slug:
            # Chuẩn hoá đã đổi ID: thêm hash để hai ID khác nhau không dùng chung file.
            digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:10]
            slug = f"{slug or 'user'}-{digest}"
        root = self.root_dir.resolve()
        path = (root / slug / "User.md").resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"Unsafe user id: {user_id!r}")
        return path

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_bytes().decode("utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Ghi bytes để không bị đổi \n -> \r\n trên Windows (file_size phải khớp UTF-8).
        path.write_bytes(content.encode("utf-8"))
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        current = self.read_text(user_id)
        if search_text not in current:
            return False
        self.write_text(user_id, current.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        return path.stat().st_size if path.exists() else 0

    # --- helper có cấu trúc -------------------------------------------------

    def facts(self, user_id: str) -> dict[str, str]:
        return parse_profile(self.read_text(user_id))

    def upsert_facts(self, user_id: str, updates: dict[str, str]) -> bool:
        """Ghi các fact mới vào User.md; trả về True nếu nội dung thay đổi."""

        if not updates:
            return False
        facts = self.facts(user_id)
        merged = merge_facts(facts, updates)
        if merged == facts and self.path_for(user_id).exists():
            return False
        self.write_text(user_id, render_profile(merged))
        return True


def merge_facts(current: dict[str, str], updates: dict[str, str]) -> dict[str, str]:
    """Fact đơn trị: bản mới thay bản cũ (correction). Field danh sách: thêm, bỏ trùng, giữ N gần nhất."""

    merged = dict(current)
    for key, value in updates.items():
        value = normalize_text(value)
        if not value:
            continue
        if key in LIST_FIELDS:
            items = [x for x in merged.get(key, "").split(LIST_SEPARATOR) if x]
            items = [x for x in items if x.casefold() != value.casefold()]
            items.append(value)
            merged[key] = LIST_SEPARATOR.join(items[-LIST_FIELD_LIMIT:])
        else:
            merged[key] = value
    return merged


def render_profile(facts: dict[str, str]) -> str:
    lines = ["# User Profile", ""]
    ordered = [k for k in PROFILE_FIELDS if k in facts] + sorted(k for k in facts if k not in PROFILE_FIELDS)
    for key in ordered:
        lines.append(f"- {key}: {facts[key]}")
    return "\n".join(lines) + "\n"


_PROFILE_LINE = re.compile(r"^- ([a-z_]+): (.+)$")


def parse_profile(text: str) -> dict[str, str]:
    facts: dict[str, str] = {}
    for line in (text or "").splitlines():
        match = _PROFILE_LINE.match(line.strip())
        if match:
            facts[match.group(1)] = match.group(2).strip()
    return facts


# ---------------------------------------------------------------------------
# Fact extraction (heuristic, tiếng Việt)
# ---------------------------------------------------------------------------

_QUESTION_CUES = re.compile(
    r"\b(là gì|tên gì|nghề gì|con gì|làm gì|ở đâu|đâu mới là|thế nào|như thế nào|phải không|có không)\b"
)
_REQUEST_START = re.compile(r"^(nhắc lại|hãy nhắc|tóm tắt|bạn có biết|bạn có thể nhắc)")


def is_question(sentence: str) -> bool:
    text = normalize_text(sentence).casefold()
    if not text:
        return False
    return text.endswith("?") or bool(_QUESTION_CUES.search(text)) or bool(_REQUEST_START.match(text))


def _is_conditional(lowered: str) -> bool:
    return lowered.startswith("nếu ") or lowered.startswith("giả sử")


# Phủ định / nhiễu đứng ngay trước "ở <địa danh>": không còn ở, từng sống ở, đi họp ở, công tác ở...
_LOC_NEGATIVE = re.compile(
    r"(không còn|không|chẳng|từng|trước đây|trước kia|hồi trước|lúc đầu mình nói|"
    r"đi họp|họp|công tác|du lịch|đi chơi|ghé|thăm|bay ra|bay vào)\b[^.;,]{0,14}$"
)
_NEGATIVE_AFTER = re.compile(r"^[\s,]*(chỉ là|không phải|nữa\b|thôi)")


def _clause_prefix(lowered: str, pos: int) -> str:
    prefix = lowered[:pos]
    cut = max(prefix.rfind(","), prefix.rfind(";"), prefix.rfind(":"))
    return prefix[cut + 1 :] if cut >= 0 else prefix


_LOC_POSITIVE = re.compile(r"(\bở|\btại|\bsang|\bđến|\btới|nơi ở(?: hiện tại)?(?: của mình)? là)\s+$")


def _extract_location(sentence: str) -> str | None:
    lowered = sentence.casefold()
    candidates: list[tuple[int, str]] = list((pos, name) for name, pos in find_known_locations(sentence))
    # Fallback cho địa danh ngoài danh sách: "sống ở / chuyển đến <Tên Riêng>".
    for match in re.finditer(r"(?:sống ở|sống tại|chuyển (?:sang|đến|tới)(?: sống)?(?: ở)?)\s+", sentence, re.IGNORECASE):
        words = sentence[match.end() :].split()
        name = []
        for word in words:
            clean = word.strip(",.;!?")
            if clean and clean[0].isupper():
                name.append(clean)
                if clean != word:
                    break
            else:
                break
        if name:
            candidates.append((match.end(), " ".join(name)))
    best: tuple[int, str] | None = None
    for pos, name in candidates:
        prefix = _clause_prefix(lowered, pos)
        after = lowered[pos + len(name) :]
        if not _LOC_POSITIVE.search(prefix):
            continue
        if _LOC_NEGATIVE.search(prefix):
            continue
        if _NEGATIVE_AFTER.search(after):
            continue
        if best is None or pos > best[0]:
            best = (pos, name)
    return best[1] if best else None


_ROLE_SUFFIX = r"(?:engineer|developer|scientist|manager|designer|analyst|researcher|architect|consultant|tester|lead)"
_ROLE_PATTERN = re.compile(
    r"(?<![\w])((?:[A-Za-z][A-Za-z0-9/+.-]*\s){0,2}" + _ROLE_SUFFIX + r")(?![\w])"
    r"|(kỹ sư(?: [\wÀ-ỹ]+){0,2}|lập trình viên|giáo viên|bác sĩ|nhà khoa học dữ liệu|sinh viên|giảng viên|kế toán)",
    re.IGNORECASE,
)
_ROLE_STOPWORDS = {"sang", "la", "lam", "van", "dang", "nghe", "minh", "toi", "giờ", "gio", "thi", "con", "khong"}
_ROLE_POSITIVE = re.compile(r"(\blàm(?: nghề)?|\blà|\bsang|\bnghề(?: nghiệp)?(?: hiện tại)?|\bvị trí)\s+$")
_ROLE_NEGATIVE = re.compile(
    r"(không còn|không phải|không|chẳng|từng|trước đây|trước kia|đừng nói|hay là|thử)\b[^.;]{0,16}$"
)


def _extract_profession(sentence: str) -> str | None:
    lowered = sentence.casefold()
    joke = "đùa" in lowered
    best: tuple[int, str] | None = None
    for match in _ROLE_PATTERN.finditer(sentence):
        start = match.start()
        role = match.group(0)
        words = role.split()
        while len(words) > 1 and words[0].casefold() in _ROLE_STOPWORDS:
            start += len(words[0]) + 1
            words = words[1:]
        role = " ".join(words)
        prefix = _clause_prefix(lowered, start)
        after = lowered[start + len(role) :]
        if not _ROLE_POSITIVE.search(prefix):
            continue
        if _ROLE_NEGATIVE.search(prefix):
            continue
        if _NEGATIVE_AFTER.search(after):
            continue
        if joke and not re.search(r"(vẫn là|nghề[^,.;]{0,25}là)\s+$", prefix):
            continue
        if best is None or start > best[0]:
            best = (start, role)
    return best[1] if best else None


def _extract_name(sentence: str) -> str | None:
    match = re.search(r"(?:mình|tôi|em|tớ)\s+tên\s+là\s+|tên\s+(?:của\s+)?(?:mình|tôi|em|tớ)\s+là\s+", sentence, re.IGNORECASE)
    if not match:
        return None
    if re.search(r"(không phải|không còn)\s*$", sentence[: match.start()].casefold()):
        return None
    name = []
    for word in sentence[match.end() :].split():
        clean = word.strip(",.;!?:")
        if clean and clean[0].isupper():
            name.append(clean)
            if clean != word:
                break
        else:
            break
    return " ".join(name) if name else None


def _value_after(pattern: str, sentence: str) -> str | None:
    match = re.search(pattern + r"\s+([^,.;!?]+)", sentence, re.IGNORECASE)
    if not match:
        return None
    value = match.group(1).strip()
    if not value or value.casefold() in {"gì", "gì đó", "cái gì"}:
        return None
    return value


_STYLE_TOPIC = re.compile(r"(trả lời|giải thích|style|bullet)")
_STYLE_PREF = re.compile(r"(muốn|thích|hãy|ưu tiên|nên|giữ)")
_STYLE_CONTENT = re.compile(r"(ngắn|gọn|bullet|ví dụ|cấu trúc|trade-off|chi tiết|lan man|rõ ý)")
_INTEREST = re.compile(
    r"(?:mình|tôi|em)\s+(?:vẫn\s+|còn\s+|đang\s+|rất\s+)*(?:thích|quan tâm(?: nhiều)?(?: đến| tới)?|đam mê)\s+(.+)",
    re.IGNORECASE,
)


def _extract_style(sentence: str) -> str | None:
    lowered = sentence.casefold()
    if not (_STYLE_TOPIC.search(lowered) and _STYLE_PREF.search(lowered) and _STYLE_CONTENT.search(lowered)):
        return None
    if re.search(r"(đừng|không)\s+(nhắc|nói)", lowered):
        return None
    start = _STYLE_TOPIC.search(lowered).start()
    # Giữ đoạn bắt đầu từ từ khoá style để không mang theo fact khác (nơi ở cũ...).
    return sentence[start:].rstrip(" .!")


def extract_profile_updates(message: str) -> dict[str, str]:
    """Chuyển lời người dùng thành fact ổn định. Bỏ câu hỏi, câu điều kiện, correction cũ và nhiễu."""

    updates: dict[str, str] = {}
    for sentence in split_sentences(message):
        if is_question(sentence):
            continue
        lowered = sentence.casefold()
        conditional = _is_conditional(lowered)

        name = _extract_name(sentence)
        if name:
            updates["name"] = name
        if not conditional:
            location = _extract_location(sentence)
            if location:
                updates["location"] = location
            profession = _extract_profession(sentence)
            if profession:
                updates["profession"] = profession

        drink = _value_after(r"đồ uống yêu thích(?: của (?:mình|tôi))?(?: vẫn)? là", sentence)
        if drink:
            updates["favorite_drink"] = drink
        food = _value_after(r"món(?: ăn)? (?:yêu thích|ruột)(?: của (?:mình|tôi))?(?: vẫn)? là", sentence)
        if food:
            updates["favorite_food"] = food
        pet = _value_after(r"(?:mình|tôi|em)\s+(?:đang\s+)?nuôi(?: một| 1)?(?: bé| con)?", sentence)
        if pet:
            updates["pet"] = pet

        style = _extract_style(sentence)
        if style:
            updates["response_style"] = style
        elif not conditional:
            interest = _INTEREST.search(sentence)
            if interest:
                value = interest.group(1).rstrip(" .!")
                if value and not re.match(r"(cách|kiểu|câu trả lời|hơn)", value.casefold()):
                    updates["interests"] = value
    return updates


# ---------------------------------------------------------------------------
# Trả lời recall từ fact (dùng chung cho cả hai agent ở chế độ offline)
# ---------------------------------------------------------------------------

_INTENTS = [
    ("name", re.compile(r"\btên\b|là ai")),
    ("location", re.compile(r"ở đâu|nơi ở|sống|còn ở|đang ở")),
    ("profession", re.compile(r"nghề|làm gì|công việc")),
    ("response_style", re.compile(r"style|kiểu trả lời|trả lời|phong cách")),
    ("interests", re.compile(r"quan tâm|là ai|mô tả")),
    ("favorite_drink", re.compile(r"đồ uống|uống gì")),
    ("favorite_food", re.compile(r"món ăn|ăn gì")),
    ("pet", re.compile(r"nuôi|thú cưng|con gì")),
]


def is_recall_request(message: str) -> bool:
    text = normalize_text(message).casefold()
    return any(is_question(s) for s in split_sentences(text)) or bool(re.search(r"(nhắc lại|tóm tắt)", text))


def requested_fields(message: str) -> list[str]:
    text = normalize_text(message).casefold()
    fields = [key for key, pattern in _INTENTS if pattern.search(text)]
    if "tóm tắt" in text and not fields:
        fields = list(PROFILE_FIELDS)
    return fields


def answer_from_facts(facts: dict[str, str], message: str) -> str:
    """Trả lời câu hỏi recall bằng fact hiện hành; chỉ dùng giá trị mới nhất, không liệt kê giá trị cũ."""

    fields = requested_fields(message) or [k for k in PROFILE_FIELDS if k in facts]
    known = [(k, facts[k]) for k in fields if facts.get(k)]
    missing = [k for k in fields if not facts.get(k)]
    if not known:
        return "Mình chưa có thông tin này trong bộ nhớ."
    parts = [f"- {PROFILE_FIELDS.get(k, k)}: {v.replace(LIST_SEPARATOR, '; ')}" for k, v in known]
    if missing:
        parts.append("- Chưa có thông tin: " + ", ".join(PROFILE_FIELDS.get(k, k) for k in missing))
    return "\n".join(parts)


def acknowledge(updates: dict[str, str]) -> str:
    if not updates:
        return "Đã ghi nhận."
    saved = ", ".join(PROFILE_FIELDS.get(k, k) for k in updates)
    return f"Đã ghi nhận: {saved}."


# ---------------------------------------------------------------------------
# Compact memory
# ---------------------------------------------------------------------------

SNIPPET_WORDS = 12
_FACT_LINE = re.compile(r"^\* ([a-z_]+): (.+)$")


def _snippet(content: str) -> str:
    words = normalize_text(content).split()
    text = " ".join(words[:SNIPPET_WORDS])
    return text + (" …" if len(words) > SNIPPET_WORDS else "")


def _render_summary(facts: dict[str, str], notes: list[str]) -> str:
    lines = [f"* {k}: {v}" for k, v in facts.items()]
    lines += [f"- {note}" for note in notes]
    return "\n".join(lines)


def _parse_summary(summary: str) -> tuple[dict[str, str], list[str]]:
    facts: dict[str, str] = {}
    notes: list[str] = []
    for line in (summary or "").splitlines():
        match = _FACT_LINE.match(line)
        if match:
            facts[match.group(1)] = match.group(2)
        elif line.startswith("- "):
            notes.append(line[2:])
    return facts, notes


def merge_summary(previous: str, messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Nén `messages` vào summary cũ: fact ổn định giữ lại (bản mới thắng), ghi chú chỉ giữ `max_items` gần nhất."""

    facts, notes = _parse_summary(previous)
    for message in messages:
        if message.get("role") != "user":
            continue  # câu trả lời của assistant suy ra từ lượt user, không cần giữ
        content = message.get("content", "")
        facts = merge_facts(facts, extract_profile_updates(content))
        notes.append("user: " + _snippet(content))
    return _render_summary(facts, notes[-max_items:])


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    return merge_summary("", messages, max_items=max_items)


@dataclass
class CompactMemoryManager:
    """Giữ nguyên message gần nhất; khi thread vượt ngưỡng thì nén phần cũ vào summary."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {"messages": [], "summary": "", "compactions": 0}
        return self.state[thread_id]

    def context_tokens(self, thread_id: str) -> int:
        thread = self.state.get(thread_id)
        if not thread:
            return 0
        total = estimate_tokens(thread["summary"])  # type: ignore[arg-type]
        return total + sum(estimate_tokens(m["content"]) for m in thread["messages"])  # type: ignore[union-attr]

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread = self._thread(thread_id)
        messages: list[dict[str, str]] = thread["messages"]  # type: ignore[assignment]
        messages.append({"role": role, "content": content})
        keep = max(0, self.keep_messages)
        if self.context_tokens(thread_id) > self.threshold_tokens and len(messages) > keep:
            old, recent = messages[: len(messages) - keep], messages[len(messages) - keep :]
            thread["summary"] = merge_summary(thread["summary"], old)  # type: ignore[arg-type]
            thread["messages"] = list(recent)
            thread["compactions"] = int(thread["compactions"]) + 1  # type: ignore[arg-type]

    def context(self, thread_id: str) -> dict[str, object]:
        thread = self.state.get(thread_id) or {"messages": [], "summary": "", "compactions": 0}
        return {
            "messages": [dict(m) for m in thread["messages"]],  # type: ignore[union-attr]
            "summary": thread["summary"],
            "compactions": thread["compactions"],
        }

    def compaction_count(self, thread_id: str) -> int:
        thread = self.state.get(thread_id)
        return int(thread["compactions"]) if thread else 0  # type: ignore[arg-type]
