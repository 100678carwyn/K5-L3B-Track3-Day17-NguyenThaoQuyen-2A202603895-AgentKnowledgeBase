# Nhật ký làm bài — Lab Day 17, Track 3 (Agent Knowledge Base)

Ghi lại từng bước đã làm: lệnh đã chạy, file đã sửa, kết quả và các sự cố gặp phải. Số liệu chi tiết và phân tích nằm trong `REPORT.md`; file này trả lời câu hỏi *đã làm gì, theo thứ tự nào, chạy lại thế nào*.

Môi trường: Python 3.14 trong `.venv`, provider `deepseek`, model `deepseek-flash` (chế độ non-thinking) cho cả tier strong lẫn fast, ngày 2026-12-01. **Chưa commit gì**: HEAD vẫn là `8e098e0`.

---

## Part 1 — Khám phá corpus

- Viết một script phân tích tạm, để ngoài repo vì đề yêu cầu không nộp code. Script đọc frontmatter của 110 trang trong `data/raw/` và tính:
  - số trang và số từ theo section;
  - trang dài nhất và ngắn nhất;
  - các cặp gần trùng, đo bằng Jaccard trên shingle 5 từ;
  - tần suất symbol trong trường `symbols:`.
- Kết quả: 11 section; trang dài nhất `timeline-js-api` (6 357 từ), ngắn nhất `examples-teammessages` (19 từ). Có 17 cặp Jaccard ≥ 0.5, gồm 34 trang, khoảng 31% corpus. `Chart.load` xuất hiện ở 12 trang.
- Phát hiện mâu thuẫn PDF (`features-pdf-export` và `features-chart-export` / `about-security`) ngay từ bước này.
- Ghi vào `REPORT.md` mục 1.

## Part 2 — Chunking, BM25, RRF

- `kb/chunking.py` → `heading_chunks`:
  - Duyệt từng dòng và giữ cờ `in_code`, để dòng `#` nằm trong code fence không bị coi là heading.
  - Breadcrumb là một stack `(level, text)`; H1 là tiêu đề trang nên bỏ qua.
  - Bỏ section rỗng. Section dài hơn `max_chars` được tách theo dòng trống (hàm phụ `_split`).
- `kb/retriever.py`:
  - `BM25.scores`: công thức Okapi BM25 với k1 = 1.5, b = 0.75.
  - `rrf`: cộng 1/(k + rank) qua các bảng xếp hạng.
- Kiểm tra: `pytest -q -k "chunk or bm25 or rrf or retrieval"` → 4 passed.
- Checkpoint 2 (chỉ đo retrieval, không tốn LLM): so `fixed` và `heading` trên cả 23 câu có gold page.

  | Chỉ số | `fixed` | `heading` |
  |---|---|---|
  | Recall@6 | 0.920 | 0.935 |
  | MRR | 0.862 | 0.946 |

- Ghi vào `REPORT.md` mục 2.

## Cấu hình provider DeepSeek

- Kiểm tra tài liệu DeepSeek (trang giá và trang thinking mode): model "flash" hiện tên là `deepseek-flash`, API tương thích OpenAI, thinking bật mặc định.
- `kb/llm.py`:
  - Thêm `_deepseek()`, gọi HTTP thẳng tới `https://api.deepseek.com/chat/completions` nên không cần thêm thư viện. Mặc định `thinking: disabled`, vì phần suy nghĩ tính vào `max_tokens` và các lời gọi judge chỉ có 200–300 token.
  - Đăng ký provider `deepseek`.
- Cập nhật `kb/config.py`, `check_setup.py`, `README.md` và `.env.example` để nhận provider mới.
- `.env`:
  - Đặt `LLM_PROVIDER=deepseek` và `MODEL_STRONG=MODEL_FAST=deepseek-flash`.
  - Giá đặt theo mức peak của DeepSeek: $0.30 / 1M token vào, $1.20 / 1M token ra (ngoài giờ cao điểm chỉ bằng một nửa).
  - Bản gốc được sao lưu trước khi sửa.
- **Sự cố:** khi in `.env` để kiểm tra, lệnh che key không chạy trên `sed` của macOS, làm lộ `OPENAI_API_KEY` trong log của phiên làm việc. **Việc cần làm: thu hồi key OpenAI đó.** Key không nằm trong repo, vì `.env` đã bị `.gitignore` chặn.

## Sửa lỗi môi trường pytest

- Lỗi 1: `ModuleNotFoundError: networkx`. Lệnh `pytest` chạy bằng bản cài qua Homebrew, không phải bản trong `.venv`. Xử lý: chạy `rehash` (hoặc dùng `python -m pytest`).
- Lỗi 2: `No module named 'kb'`. Lệnh `pytest` không thêm thư mục gốc repo vào `sys.path`. Xử lý: thêm `pytest.ini` với `pythonpath = .` và `testpaths = tests`. Không đụng gì tới `tests/`.

## Part 3 — Agentic loop

- `kb/agentic_rag.py`:
  - `judge`: prompt gồm câu hỏi, bằng chứng, danh sách slug đang có và các hành động trước đó (kèm yêu cầu không lặp lại); gọi tier fast. Nếu phản hồi lỗi, có `action` lạ, `arg` rỗng hoặc `sufficient=true` thì đều chuyển thành `answer`.
  - `answer`: search ban đầu → vòng lặp judge → gọi tool → gộp bằng chứng (bỏ trùng theo id). Dừng khi judge chọn answer, khi bị kẹt (hành động không thêm gì mới) hoặc khi hết `max_steps`. Mỗi bước trong trace có trường `added`.
- `kb/llm.py`: cache key giờ phân biệt chế độ thinking và non-thinking của DeepSeek, để hai chế độ không dùng chung kết quả.
- Đã chạy agentic và flat trên 25 câu. Agentic tốn 2.4 lời gọi / câu so với 1.0 của flat, và khoảng 2.3 lần token vào.
- Không câu nào trong đề kích hoạt `follow_links`, nên trace minh hoạ `follow_links` dùng một câu tự đặt. Báo cáo có ghi rõ điều này.
- Thử bật `DEEPSEEK_THINKING=enabled` trên 6 câu: kết quả không đổi.
- Ghi vào `REPORT.md` mục 3.

## Part 4 — Compiled wiki

- `kb/compile_wiki.py`:
  - `page_notes`: prompt gồm danh sách topic và trang (cắt ở 6 000 ký tự). Chỉ giữ topic có trong `TOPICS`; nếu không còn topic nào thì mặc định là `examples` hoặc `getting-started`. Tối đa 10 fact.
  - `find_near_duplicates`: Jaccard trên shingle, chỉ so các trang khác section. Cặp giống nhau nhất được xét trước; trang gốc là slug đứng trước theo thứ tự chữ cái, và không bao giờ bị ánh xạ tiếp sang trang khác.
  - `compile_topic`: facts được ghi `[slug] fact`, chia thành facts của trang thuộc topic và related facts từ trang khác, kèm danh sách trang trùng, rồi gọi tier strong.
- Lệnh đã chạy:
  - `python -m kb.compile_wiki --limit 10`: chạy thử, $0.014.
  - `python -m kb.compile_wiki`: 22 bài wiki, 16 trang trùng, 24 dòng lint, 122 lời gọi, **$0.1355**.
  - `--ask "Does PDF export…"`: trả lời có nêu mâu thuẫn và trích cả hai phía.
- Đã kiểm tra từng dòng `CONFLICT` quan trọng trên trang gốc. Có 4 mâu thuẫn thật: PDF, obfuscation, Leaflet, lensScrollbar. Các dòng còn lại là dương tính giả, đã phân loại trong `REPORT.md` mục 4.

## Part 5 — Knowledge graph

- `kb/graph_build.py`:
  - `deterministic_layer`: node `page:`, `section:`, `sym:`, `obj:`; cạnh `IN_SECTION`, `NEXT`, `LINKS_TO` (chỉ tới trang có tồn tại), `MENTIONS`, `MEMBER_OF`.
  - `extract_triples`: loại triple có relation ngoài ontology, entity rỗng hoặc evidence sai. Type lạ được ép về `Feature`. Lý do loại được ghi vào `out/triple_stats.jsonl` (file này không ghi khi chạy test với stub).
  - `derived_layer`: `MENTIONED_IN` cho mỗi cặp (entity, trang) duy nhất; `RELATED` hai chiều có `weight` giữa hai trang chia sẻ ≥ 2 concept.
  - `similar_layer` (stretch): đã viết, nhưng chưa chạy `--similar`.
- Lệnh đã chạy:
  - `python -m kb.graph_build --no-llm`: 398 node / 1 398 cạnh, khớp con số README dự kiến.
  - `WORKERS=8 python -m kb.graph_build`: 1 170 node / 4 543 cạnh, 110 lời gọi, **$0.109**.
- Không triple nào bị loại (995/995). Triple sai lọt qua bộ lọc: `3D View -REQUIRES-> WebGL`, có evidence là chuỗi menu.

## Part 6 — GraphRAG

- `kb/graph_rag.py`:
  - `seeds`: khớp nhãn dài trước, khớp nguyên từ, và che đoạn đã khớp để nhãn ngắn hơn không khớp lại; nhãn một từ phải dài ≥ 4 ký tự. Thêm các trang từ top-3 chunk BM25.
  - `expand`: BFS theo cả cạnh vào lẫn ra, bỏ `SKIP_RELATIONS`. Hub có bậc > 40 được thăm nhưng không mở rộng tiếp, trừ khi là seed. Mỗi cạnh chỉ lấy một lần.
  - `textualize`: giữ cạnh lớp llm và `RELATED`/`LINKS_TO`/`MENTIONS`, xếp theo `_edge_score`, lấy top 40 fact; chọn top 6 trang theo số lần được trích, rồi gắn chunk BM25 tốt nhất của mỗi trang.
- Checkpoint 6 (q11): subgraph 256 node chạm tới 64 trang, có cả 3 trang gold. Bỏ hub cut-off thì subgraph thành 500 node / 97 trang, nhưng context không đổi.
- **Sự cố:** với câu 3D/map, `deepseek-flash` lần đầu trả "does not cover", gọi lại thì trả đúng; generator không ổn định giữa các lần gọi. Lần gọi lại không dùng cache đã ghi một dòng mới vào cache, nên cache hiện giữ câu trả lời đúng cho context đó.

## Part 7 — Benchmark

- `kb/benchmark.py`:
  - `page_recall`: trả `None` khi câu không có gold page.
  - `judge`: câu unanswerable mà câu trả lời chứa câu từ chối thì cho 1 điểm, không gọi LLM. Các trường hợp khác gọi tier strong; điểm được ép về mức gần nhất trong {0, 0.5, 1}, parse lỗi thì 0.
- Lệnh đã chạy:
  - `python -m kb.benchmark --systems flat,agentic --ids q01,q11`: chạy thử.
  - `python -m kb.benchmark`: 6 hệ thống × 25 câu, 0 lỗi. Kết quả trong `out/benchmark.md`.

  | Hệ thống | flat | agentic | hybrid | graph | wiki | closed_book |
  |---|---|---|---|---|---|---|
  | Accuracy | 96% | 98% | 92% | 84% | 76% | 24% |

- Phân tích bổ sung (script tạm, không nộp):
  - **Hoà vốn:** wiki và graph không bao giờ hoà vốn so với flat. Graph hoà vốn so với agentic sau khoảng 4 700 câu.
  - **Bootstrap** 1 000 lần, seed 0.
  - **Kiểm tra tay 5 câu:** đồng ý với judge 4/5. Câu không đồng ý là closed_book q23. Phần kiểm tra này do trợ lý AI thực hiện; **bạn nên tự đọc lại 5 câu đó** trước khi nộp, vì đề yêu cầu kiểm tra bằng tay.
- Ghi vào `REPORT.md` mục 0 và mục 4–8.

---

## Tự kiểm tra cuối (self-check)

| Hạng mục | Kết quả |
|---|---|
| `pytest -q` | 20 passed |
| Còn `NotImplementedError` trong `kb/` | Không |
| Có sửa `tests/` hoặc `data/questions.json` | Không (`git diff` rỗng) |
| Có hard-code id câu hỏi hoặc gold page trong `kb/` | Không |
| Key hoặc token trong file sẽ commit | Không. `.env`, `out/cache`, `out/graph.*`, `data/wiki/*.md` đều bị `.gitignore` chặn |
| `out/` | Chỉ `benchmark.md` và `index_costs.json` hiện ra để commit |
| `out/benchmark.md` | Đủ 6 hàng hệ thống × 25 câu |
| Đã commit hay push | **Chưa.** HEAD vẫn là `8e098e0` |

## Tổng chi phí LLM (DeepSeek, giá peak)

| Hạng mục | Chi phí |
|---|---|
| Wiki | $0.136 |
| Graph | $0.109 |
| Benchmark | $0.10 (theo giá ghi trong `out/bench_results.jsonl`) |
| Lời gọi judge và các thử nghiệm Part 3, Part 6 | vài cent |
| **Tổng** | **khoảng $0.40** |

Con số benchmark $0.10 tính theo giá ghi ở từng dòng kết quả; một phần trong đó là cache hit, nên số tiền thực trả thấp hơn.

## Việc còn lại (người làm bài tự làm)

1. **Thu hồi `OPENAI_API_KEY`** đã bị lộ trong log.
2. Đọc lại `REPORT.md`, nhất là mục 7.4 (kiểm tra tay judge). Báo cáo hiện khoảng 4 350 từ, có thể vượt giới hạn "≤ 4 trang"; nên rút gọn nếu cần.
3. **Tên repo:** đề yêu cầu `K5-L3-Track3-DAY17-HoVaTen-MSSV-AgentKnowledgeBase`. `origin` hiện trỏ tới `K5-L3B-Track3-Day17-…`; nên đối chiếu lại với mẫu của lớp.
4. Khi sẵn sàng, tự commit và push theo `SUBMISSION.md`. Ngoài các file đề yêu cầu (`kb`, `out/benchmark.md`, `out/index_costs.json`, `REPORT.md`), cân nhắc commit thêm `pytest.ini` (để lệnh `pytest -q` chạy được), `.env.example`, `README.md`, `check_setup.py` (thay đổi cho provider DeepSeek) và file nhật ký này.

## Chạy lại từ đầu

Mọi lời gọi LLM đã cache trong `out/cache/llm_cache.jsonl`, nên chạy lại không tốn tiền.

```bash
source .venv/bin/activate
pytest -q
python -m kb.compile_wiki
python -m kb.graph_build
python -m kb.benchmark            # hoặc --report để chỉ dựng lại out/benchmark.md
```
