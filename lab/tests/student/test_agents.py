from __future__ import annotations

import unicodedata
from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens, extract_profile_updates


def make_config(tmp_path: Path):
    """Config cô lập: state trong tmp_path, ngưỡng compact nhỏ để compact xảy ra nhanh."""

    config = load_config(tmp_path)
    return replace(
        config,
        state_dir=tmp_path / "state",
        compact_threshold_tokens=80,
        compact_keep_messages=2,
    )


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("kha") == ""
    assert store.file_size("kha") == 0

    path = store.write_text("kha", "- location: Cần Thơ\n- pet: mèo mướp\n")
    assert path.name == "User.md" and path.exists()
    assert path.resolve().is_relative_to((tmp_path / "profiles").resolve())

    # edit thay đúng một lần, chuỗi không có thì trả False và không đổi file
    assert store.edit_text("kha", "Cần Thơ", "Vũng Tàu") is True
    assert store.edit_text("kha", "Hải Phòng", "x") is False
    assert store.read_text("kha") == "- location: Vũng Tàu\n- pet: mèo mướp\n"
    assert store.file_size("kha") == len("- location: Vũng Tàu\n- pet: mèo mướp\n".encode("utf-8"))

    # upsert fact có cấu trúc: correction thay fact cũ, user khác không bị ảnh hưởng
    store.write_text("other", "- location: Hà Nội\n")
    store.upsert_facts("kha", {"location": "Đà Lạt"})
    assert store.facts("kha")["location"] == "Đà Lạt"
    assert "Vũng Tàu" not in store.read_text("kha")
    assert store.facts("other") == {"location": "Hà Nội"}
    # hai ID chỉ khác ký tự đặc biệt không được dùng chung file
    assert store.path_for("a.b") != store.path_for("a_b")


def test_compact_trigger(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    manager = CompactMemoryManager(config.compact_threshold_tokens, config.compact_keep_messages)
    manager.append("t", "user", "Mình tên là Bảo Châu. Mình nuôi một con mèo mướp.")
    assert manager.compaction_count("t") == 0
    filler = [f"Đoạn bối cảnh dài số {i}. " + "Nội dung kỹ thuật lặp lại. " * 15 for i in range(6)]
    for text in filler:
        manager.append("t", "user", text)

    ctx = manager.context("t")
    assert manager.compaction_count("t") >= 2
    assert ctx["compactions"] == manager.compaction_count("t")
    # recent giữ đúng nội dung và thứ tự
    assert ctx["messages"] == [{"role": "user", "content": t} for t in filler[-2:]]
    # summary vẫn giữ fact cũ qua nhiều lần nén và ngắn hơn phần lịch sử đã thay thế
    summary = _norm(ctx["summary"])
    assert "bảo châu" in summary and "mèo mướp" in summary
    replaced = sum(estimate_tokens(t) for t in filler[:-2]) + estimate_tokens("Mình tên là Bảo Châu.")
    assert estimate_tokens(ctx["summary"]) < replaced
    # thread khác độc lập
    assert manager.compaction_count("other") == 0 and manager.context("other")["messages"] == []


def test_cross_session_recall(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    advanced = AdvancedAgent(config, force_offline=True)
    baseline = BaselineAgent(config, force_offline=True)
    teach = [
        "Mình tên là Bảo Châu.",
        "Mình đang sống ở Cần Thơ và làm data analyst.",
        "Mình không còn ở Cần Thơ nữa, giờ mình chuyển sang sống ở Đà Lạt.",
        "Vũng Tàu chỉ là nơi đi công tác, mình không sống ở đó.",
    ]
    for msg in teach:
        advanced.reply("chau", "learn", msg)
        baseline.reply("chau", "learn", msg)
    # câu hỏi không được ghi đè fact
    advanced.reply("chau", "q", "Mình có sống ở Vũng Tàu không?")
    assert extract_profile_updates("Mình có sống ở Vũng Tàu không?") == {}

    question = "Mình tên gì, đang sống ở đâu và làm nghề gì?"
    restarted = AdvancedAgent(config, force_offline=True)
    answer = _norm(restarted.reply("chau", "fresh", question)["response"])
    assert "bảo châu" in answer and "đà lạt" in answer and "data analyst" in answer
    assert "cần thơ" not in answer and "vũng tàu" not in answer

    # Baseline: nhớ trong thread cũ, quên ở thread mới, không tạo User.md
    assert "bảo châu" in _norm(baseline.reply("chau", "learn", question)["response"])
    assert "bảo châu" not in _norm(baseline.reply("chau", "fresh", question)["response"])
    assert baseline.memory_file_size("chau") == 0

    # user khác không thấy hồ sơ của chau
    other = _norm(restarted.reply("someone_else", "fresh", question)["response"])
    assert "bảo châu" not in other and "đà lạt" not in other


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    advanced.reply("reader", "long", "Mình tên là Bảo Châu.")
    baseline.reply("reader", "long", "Mình tên là Bảo Châu.")
    for i in range(30):
        text = f"Lượt {i}: " + "Bối cảnh dài về pipeline dữ liệu và giám sát mô hình. " * 8
        baseline.reply("reader", "long", text)
        advanced.reply("reader", "long", text)

    assert advanced.compaction_count("long") > 0
    assert baseline.compaction_count("long") == 0
    adv, base = advanced.prompt_token_usage("long"), baseline.prompt_token_usage("long")
    assert 0 < adv < base / 2
    # giảm prompt nhưng không mất fact: hỏi trong chính thread dài vẫn nhớ tên
    assert "bảo châu" in _norm(advanced.reply("reader", "long", "Mình tên gì?")["response"])
    # token hội thoại (user + assistant) không phụ thuộc compact: hai agent cùng input nên gần nhau
    assert advanced.token_usage("long") > 0 and baseline.token_usage("long") > 0
