# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Cao Trung Hiếu
- MSSV: 2A202603993
- Link repo: https://github.com/HieuCaoTlu/K5-L3B-Track3-Day18-CaoTrungHieu-2A202603993-MemorySystems4Agent — commit code đã chạy: `fab9df1fdb1654067011e421e7fe56078792d5dc`
- Môi trường: Windows 11, Python 3.12.13, venv chỉ cài `lab/config/requirements.txt` (pytest 8.4.2, python-dotenv, tabulate). Chạy offline, không API key.
- Lệnh (từ root repo):

```bash
python -m pip install -r lab/config/requirements.txt
python lab/tools/check_frozen.py
python lab/tools/test_lab.py lab/tests/autograder -q   # 27 passed
python lab/tools/test_lab.py lab/tests/student -q      # 4 passed
python lab/src/benchmark.py
python lab/tools/test_lab.py -q                        # 51 passed
```

## Thiết kế CP1–CP3

**Ba lớp memory tách biệt:**

| Lớp | Nơi lưu | Vai trò |
|---|---|---|
| Short-term | `CompactMemoryManager.state[(user, thread)]["messages"]` | Giữ nguyên `keep_messages` message gần nhất của thread |
| Compact summary | `state[...]["summary"]` (RAM, theo thread) | Nén phần lịch sử cũ khi vượt `threshold_tokens` |
| Persistent | `state/profiles/<user>/User.md` | Fact ổn định của user, đọc lại được sau khi tạo instance mới |

- **Estimator** (`estimate_tokens`): `ceil(len(text.strip()) / 4)`, chuỗi rỗng = 0. Dùng chung cho cả hai agent, compact và benchmark.
- **`UserProfileStore`**: mỗi user một file `<root>/<slug>/User.md`. `path_for` thay ký tự ngoài `[A-Za-z0-9_-]` bằng `_`; nếu ID bị đổi thì thêm 10 ký tự SHA-256 của ID gốc để `a.b` và `a_b` không dùng chung file; cuối cùng `resolve()` và kiểm tra `is_relative_to(root)` (sai thì `ValueError`). Ghi bằng `write_bytes` UTF-8 để Windows không đổi `\n` thành `\r\n` (kích thước file đúng byte). `edit_text` chỉ thay lần xuất hiện đầu, trả `False` khi không thấy. Thêm helper `facts()`/`upsert_facts()`.
- **Định dạng hồ sơ**: markdown key-value (`- location: Huế`). Field đơn trị (name, location, profession, drink, food, pet) thì giá trị mới **ghi đè** giá trị cũ, nên correction không để lại fact hết hiệu lực. `response_style` và `interests` là danh sách, giữ tối đa 3 ghi chú gần nhất (bỏ trùng) để file không phình vô hạn.
- **Trích fact** (`extract_profile_updates`): tách câu bằng `split_sentences`, bỏ câu hỏi (kết thúc `?`, có "là gì / ở đâu / tên gì / có… không", hoặc mở đầu "nhắc lại / tóm tắt"). Câu điều kiện ("Nếu…") không được cập nhật nơi ở/nghề.
  - *Nơi ở*: dùng `find_known_locations` (kèm fallback "sống ở/chuyển đến + Tên Riêng"). Chỉ nhận địa danh đứng sau "ở / tại / sang / nơi ở hiện tại là". Loại địa danh có phủ định hoặc nhiễu ngay trước ("không còn ở", "từng", "lúc đầu mình nói", "đi họp", "công tác", "bay ra"…) hoặc theo sau là "chỉ là / không phải". Nếu câu còn nhiều ứng viên thì lấy cái cuối, ví dụ "từ Huế sang Đà Nẵng" → Đà Nẵng.
  - *Nghề*: regex vai trò (`… engineer/manager/analyst…`, "kỹ sư…", "giáo viên"…), cần tiền tố "làm / là / sang / nghề". Loại khi có "không còn / đừng nói / hay là". Câu có chữ "đùa" chỉ nhận vai trò đứng sau "vẫn là".
  - *Tên, đồ uống, món ăn, thú cưng*: mẫu "tên là X", "đồ uống yêu thích là X", "món… yêu thích/ruột là X", "nuôi … X".
  - *Style*: câu nói về trả lời/giải thích, có động từ ý muốn và nội dung style (ngắn, gọn, bullet, ví dụ…). Chỉ lưu đoạn bắt đầu từ từ khoá style để không kéo theo fact khác.
- **Compact** (`CompactMemoryManager.append`): sau mỗi lần append, nếu `tokens(summary) + Σ tokens(messages) > threshold` và còn nhiều hơn `keep_messages` message thì phần cũ được `merge_summary` vào summary trước đó và counter tăng 1. Counter tính riêng theo thread. Summary gồm hai phần: (1) dòng fact `* key: value` trích từ message cũ, giữ qua mọi lần nén, bản mới thắng; (2) tối đa 6 ghi chú, mỗi ghi chú lấy 12 từ đầu của một lượt user. Vì vậy summary có kích thước gần như cố định thay vì nối dài văn bản cũ.
- **Baseline** (`agent_baseline.py`): session theo khoá `(user, thread)`. Prompt mỗi lượt là tổng token của toàn bộ lịch sử thread, gồm message hiện tại đúng một lần. Câu hỏi recall chỉ được trả lời từ fact trích ra *trong chính thread đó*. Baseline không ghi file nên thread mới sẽ quên.
- **Advanced** (`agent_advanced.py`): thứ tự xử lý là trích fact → `upsert_facts` vào User.md → append user → đo prompt = `User.md + summary + recent` → sinh response từ hồ sơ trên đĩa → append assistant → cộng counter. Compact memory dùng khoá `(user, thread)` để hai user trùng tên thread không thấy lịch sử của nhau. Response chỉ in giá trị hiện hành của các field được hỏi, nên không liệt kê cả nơi ở cũ lẫn mới.

## Hai bảng benchmark CP4

Log đầy đủ: [`lab/results/benchmark.txt`](../../lab/results/benchmark.txt) (`compact_threshold_tokens=600`, `compact_keep_messages=4`).

**Standard** — 10 conversation · 101 lượt · 14 câu recall

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2414 | 10919 | 0.00 | 1.00 | 0 | 0 |
| Advanced | 2839 | 23298 | 1.00 | 5.00 | 589 | 0 |

**Long-Context Stress** — 1 conversation · 16 lượt · 3 câu recall

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2713 | 21644 | 0.00 | 1.00 | 0 | 0 |
| Advanced | 2914 | 10487 | 1.00 | 5.00 | 799 | 14 |

- **Recall**: chuẩn hoá NFC + `casefold()` cho cả response và expected. Đủ mọi chuỗi = 1, một phần = 0.5, không có hoặc expected rỗng = 0. Kết quả là trung bình trên các câu recall.
- **Quality (0–5, heuristic)**: `3 × recall_points` + 1 nếu ≤ 80 từ (0.5 nếu ≤ 160) + 1 nếu không rơi vào "chưa có thông tin / không biết / không nhớ"; chuỗi rỗng = 0. Đây là heuristic offline, **không** phải đánh giá ngữ nghĩa của LLM. Baseline được 1.0 vì câu trả lời ngắn nhưng thừa nhận không biết.
- **Phạm vi đếm**: *Agent tokens* = Σ (user + assistant) của mọi lượt training và recall. *Prompt tokens* = Σ context thực sự dùng ở từng lượt. *Compactions* = Σ trên mọi thread của suite, kể cả thread recall. *Memory growth* = Σ (kích thước User.md sau − trước) trên các user của suite.
- **Giao thức**: mỗi agent của mỗi suite chạy trong một `tempfile.TemporaryDirectory` riêng (`dataclasses.replace(config, state_dir=…)`). Training thread riêng cho từng conversation. Mỗi câu recall có một thread mới ngay sau conversation. `expected_contains` chỉ được đưa vào hàm chấm. Hồ sơ được giữ qua các conversation trong cùng suite.
- **Lặp lại**: chạy `benchmark.py` hai lần, `diff` hai output **giống hệt nhau**.

## Phân tích và test CP5

- **Recall qua instance mới**: Advanced đọc `User.md` từ đĩa ở mỗi lượt, nên tạo instance mới với cùng `state_dir` vẫn trả lời được. Baseline trả "chưa có thông tin" ở mọi thread recall nên recall = 0.
- **Advanced tốn hơn ở hội thoại ngắn (Standard)**: prompt 23298 so với 10919. Mỗi conversation chỉ khoảng 10 lượt ngắn nên lịch sử chưa bao giờ vượt 600 token, compact = 0. Trong khi đó Advanced phải nạp thêm toàn bộ `User.md` (khoảng 150 token) vào mọi lượt. Agent tokens của Advanced cũng cao hơn (2839 so với 2414) vì câu trả lời recall dài hơn câu "chưa có thông tin" của Baseline. Đây là chi phí để có recall 1.0.
- **Compact ở thread dài (Stress)**: mỗi lượt dài khoảng 150–200 token. Prompt của Baseline tăng gần bậc hai theo số lượt (Σ lịch sử). Advanced compact 14 lần, prompt mỗi lượt gần như cố định (profile + summary khoảng 200 token + 4 message gần nhất), nên tổng prompt chỉ bằng **~48%** của Baseline (10487 so với 21644). Test `test_compact_reduces_prompt_load_on_long_thread` cho thấy cùng xu hướng và kiểm tra thêm rằng fact cũ vẫn còn sau khi nén.
- **Token hội thoại khác token prompt**: token hội thoại chỉ đếm mỗi message một lần. Token prompt đếm lại toàn bộ context ở mỗi lượt, và đây mới là phần compact giảm được.
- **Memory growth**: 589 B và 799 B. File bị chặn tăng nhờ field đơn trị ghi đè và field danh sách giới hạn 3 mục. Đổi lại, các preference cũ hơn 3 mục sẽ bị quên.
- **Rủi ro và giới hạn**:
  - Heuristic regex có thể bắt sai, ví dụ ghi chú `interests` ở stress còn chứa câu bàn về summary, hoặc bỏ sót cách nói chưa gặp. Một fact sai khi đã vào User.md sẽ được dùng lại ở mọi phiên.
  - Summary chỉ giữ fact và 12 từ đầu mỗi lượt, nên mất các chi tiết như 4 chủ đề tin tức của stress test. Bài offline không hỏi recall về chúng nên bảng không thể hiện việc mất thông tin này.
  - Recall so khớp chuỗi không chứng minh câu trả lời đúng ý. Vì vậy test correction còn kiểm tra rằng giá trị cũ **không** xuất hiện.
  - Token là ước lượng theo ký tự/4, không phải hoá đơn API.
- **Bốn test cá nhân** (`lab/tests/student/test_agents.py`, log [`pytest-student.txt`](../../lab/results/pytest-student.txt)), dùng dữ liệu ngoài dataset (Bảo Châu, Cần Thơ → Đà Lạt, data analyst, Vũng Tàu là nơi công tác):
  1. `test_user_markdown_read_write_edit`: đọc file chưa có, ghi, edit đúng một lần, edit chuỗi không có, size theo byte UTF-8, upsert correction, cô lập user, `a.b` và `a_b` không trùng file.
  2. `test_compact_trigger`: nén ≥ 2 lần; recent giữ đúng nội dung và thứ tự; summary vẫn có tên và thú cưng từ lượt đầu, ngắn hơn phần lịch sử bị thay; thread khác độc lập.
  3. `test_cross_session_recall`: Advanced sau restart trả lời đúng tên, nơi ở mới, nghề, và không nhắc nơi cũ hay nơi công tác. Câu hỏi không bị ghi thành fact. Baseline nhớ trong thread cũ nhưng quên ở thread mới, không có file. User khác không thấy hồ sơ.
  4. `test_compact_reduces_prompt_load_on_long_thread`: prompt của Advanced < ½ Baseline, đồng thời vẫn nhớ tên trong thread dài đã bị nén.
- **Lỗi đã tìm và sửa**:
  - Câu "Tên mình và nơi mình đang sống là gì?" không trả về nơi ở, vì intent location chỉ khớp "sống ở". Mở rộng thành "sống" thì autograder `test_advanced_recalls_after_instance_restart` chuyển từ fail sang pass.
  - Câu recall "Nhắc lại style trả lời mình thích và đồ uống…" (không có `?`) từng bị ghi vào `interests`. Đã coi câu mở đầu "nhắc lại / tóm tắt" là yêu cầu, không phải fact, rồi chạy lại benchmark và kiểm tra hồ sơ.

## Bonus và tự đánh giá

Không làm bonus (B1–B3), kể cả live mode. Core chạy offline hoàn toàn.

Tự chấm phần bắt buộc: C1 5 · C2 10 · C3 15 · C4 10 · C5 15 · C6 10 · C7 10 · C8 10 · C9 5 · C10 10 = **100/100** (dự kiến). Bonus **0/10**. Hạn chế chính là extraction theo heuristic chưa bao phủ mọi cách diễn đạt.

## AI, tài liệu tham khảo và khó khăn
- **AI**: hỗ trợ giải đáp thắc các checkpoint, hỗ trợ gợi ý sửa lại code khi đọc code gốc của mình
- **Tài liệu**: tài liệu trong repo (`docs/contracts.md`, `docs/CHECKPOINTS.md`, `docs/student_guide.md`), helper `vi_text.py`.
- **Khó khăn**: phân biệt nơi ở thật với địa danh trong câu đính chính, câu điều kiện và nhiễu ("đi họp", "câu đùa"); giữ summary đủ nhỏ để giảm prompt mà vẫn giữ fact sau nhiều lần nén.
