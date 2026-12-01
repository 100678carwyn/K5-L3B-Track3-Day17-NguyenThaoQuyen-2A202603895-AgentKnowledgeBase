# Báo cáo Lab Day 17 — Agent Knowledge Base

**Họ tên:** Nguyễn Thảo Quyên · **MSSV:** 2A202603895 · **Provider / model:** `LLM_PROVIDER=deepseek`, `MODEL_STRONG=deepseek-flash`, `MODEL_FAST=deepseek-flash` (non-thinking)

## 0. Đọc repo (mục 0.1)

1. **Vì sao công bằng:** mọi hệ thống đều gọi chung `llm.chat()` (`kb/llm.py`), cùng client, cùng model theo tier và cùng `max_tokens`. Câu trả lời cuối do cùng hàm `flat_rag.generate()` với cùng `ANSWER_SYSTEM` sinh ra. Vì vậy chênh lệch accuracy chỉ đến từ *context* mà mỗi hệ thống đưa vào. Cache theo hash nội dung giúp chạy lại cho kết quả ổn định, và cache hit vẫn tính lại latency gốc. **Token của thread song song:** `llm.imap()` cho mỗi worker một bộ đếm `Usage` riêng (thread-local). Khi worker xong, `_merge()` cộng bộ đếm đó vào `Usage` của thread gọi (parent), có `_lock` bảo vệ. Nhờ vậy chi phí index và benchmark không bị mất phần chạy song song.
2. **Metadata:** `url`, `title`, `section`, `prev`, `next`, `links`, `symbols` (frontmatter), sau đó là phần markdown.
   - `next` dùng cho cạnh `NEXT` (Part 5) và được tool `follow_links` liệt kê như "(next page)" (Part 3). `prev` chỉ được crawl lưu lại, không có module nào dùng.
   - `links` dùng cho tool `follow_links` (Part 3) và cạnh `LINKS_TO` (Part 5, sau đó GraphRAG đi theo ở Part 6).
   - `symbols` dùng cho cạnh `MENTIONS` và `MEMBER_OF`, và qua đó tạo ra `RELATED` (Part 5). GraphRAG dùng chúng làm seed (Part 6).
3. **Các loại câu (25 câu):** single_hop 13, multi_hop 4, cross_component 3, aggregation 2, unanswerable 2, conflict 1. *Dự đoán trước khi chạy:* flat RAG sẽ thua ở multi_hop và cross_component (cần ghép 2 trang, top-k dễ bị một trang chiếm hết) và ở conflict (phải thấy cả hai phía mâu thuẫn). Đối chiếu ở mục 7: dự đoán đúng với conflict, sai với multi_hop và cross_component (flat đạt 100%).

## 1. Khám phá corpus

110 trang, độ dài tính theo số từ của phần thân (bỏ frontmatter).

| Section | Số trang | Tổng số từ | TB | Min | Max |
|---|---|---|---|---|---|
| timeline-js | 24 | 15 356 | 639 | 32 | 6 357 |
| timeline-react | 21 | 13 147 | 626 | 50 | 5 315 |
| examples | 13 | 1 260 | 96 | 19 | 399 |
| features | 12 | 10 685 | 890 | 259 | 2 247 |
| installing | 10 | 5 928 | 592 | 117 | 1 269 |
| basics | 8 | 8 177 | 1 022 | 194 | 2 594 |
| best-practices | 7 | 4 261 | 608 | 200 | 1 135 |
| integrations | 6 | 2 998 | 499 | 200 | 1 358 |
| about | 5 | 2 122 | 424 | 262 | 622 |
| graph-nexus | 3 | 4 328 | 1 442 | 242 | 2 180 |
| site | 1 | 633 | 633 | 633 | 633 |

- **Trang dài nhất:** `timeline-js-api` (6 357 từ), `timeline-react-api` (5 315), `basics-combos` (2 594). **Ngắn nhất:** `examples-teammessages` (19), `examples-projecttimeline` (20), `examples-paymentsinvestigation` (21).
- **Gần trùng** (Jaccard trên 5-gram từ): 2 cặp ≥ 0.9 (`handling-time` 0.98, `time-zones` 0.97), 10 cặp ≥ 0.7, 17 cặp ≥ 0.5 (34 trang ≈ 31% corpus). 16/19 chủ đề có cả bản `timeline-js` và `timeline-react` đạt ≥ 0.5. Ba cặp khác nhau rõ: `export` 0.22, `getting-started` 0.24, `migration` 0.32.
- **Top symbol** (trường `symbols:`, chỉ 34/110 trang có, 266 symbol khác nhau): `Chart.load` 12 trang, `Chart.layout` 10, `Chart.foreground` 8; `Graph.neighbours`, `Chart.setProperties`, `Chart.expand`, `Chart.options`, `Chart.merge` mỗi symbol 6 trang. Trung bình 3.2 link/trang; hub `graph-nexus-api` có 73 link.

**Nhận xét.** Corpus có ba đặc điểm gây khó cho retrieval theo chunk.

1. *Trùng lặp:* khoảng 31% số trang là cặp js/react gần y hệt. Top-k vì vậy dễ bị chiếm bởi hai chunk giống nhau. Ngược lại, những cặp khác nhau đúng ở chi tiết cần trả lời (`migration`, q14) lại dễ khiến mô hình trả lời nhầm phiên bản.
2. *Thông tin rải nhiều trang:* ví dụ `Chart.load` nằm ở 12 trang. Độ dài trang cũng lệch cực đoan: trang API hơn 6 000 từ, cắt ra thì các chunk mất ngữ cảnh; trang examples chỉ khoảng 20 từ, gần như không có tín hiệu cho BM25.
3. *Mâu thuẫn:* `features-chart-export` hướng dẫn dùng option `fonts` để nhúng font và nói `chart.export` cũng hỗ trợ PDF. Trong khi đó `features-pdf-export` ghi PDF chỉ dùng Helvetica, không nhúng font, không cần `fonts`. Nếu chỉ lấy được một chunk thì không phát hiện được mâu thuẫn này (q11).

## 2. Chunking, BM25, flat RAG

`fixed`: 499 chunk (cửa sổ 1 200 ký tự, overlap 200). `heading`: 808 chunk, trung vị 386 ký tự, dài nhất 3 578 ký tự (một đoạn văn không có dòng trống nên không tách được). Bảng dưới đo trên cả 23 câu có gold page, chỉ đếm theo retrieval (số gold page lọt vào top-6).

| Câu hỏi | Gold page | `fixed` top-6 có gold? | `heading` top-6 có gold? |
|---|---|---|---|
| q01 | integrations-webgl | 1/1 | 1/1 |
| q04 | basics-combos, basics-layout-basics | 2/2 | 2/2 |
| q06 | features-self-links, features-graph-centrality | 2/2 | 2/2 |
| q09 | basics-map-mode, basics-combos | 1/2 | 1/2 |
| q10 | features-3d-view, basics-map-mode | 1/2 | 1/2 |
| **q11** | features-pdf-export, about-security, integrations-third-party-libraries | **2/3** | **3/3** |
| q14 | timeline-react-migration, timeline-js-migration | 2/2 | 2/2 |
| q18 | about-deprecation-process, installing-upgrading | 1/2 | 1/2 |
| q23 | about-performance, basics-combos, basics-layout-basics | 3/3 | 3/3 |
| *23 câu* | *gold-page recall@6 trung bình* | *0.920* | *0.935* |

Các câu còn lại (14 câu single-hop/aggregation) đều 1/1 ở cả hai chiến lược.

| Chỉ số (23 câu) | `fixed` | `heading` |
|---|---|---|
| Recall@6 (trang) | 0.920 | 0.935 |
| MRR (chunk gold đầu tiên) | 0.862 | **0.946** |
| Số trang khác nhau trong top-6 | 3.7 | 3.3 |

`heading` thắng nhẹ về recall, nhờ q11: chunk `PDF Export > …` lọt vào top-6, còn `fixed` thì không. Chênh lệch rõ hơn ở MRR: 0.95 so với 0.86, tức gold page thường đứng hạng 1. Ví dụ với câu "How do I check WebGL support?", `heading` xếp đúng section `WebGL > How to check if your environment supports WebGL` ở hạng 1. Đổi lại, chunk nhỏ khiến nhiều chunk của cùng một trang chiếm top-6, nên `heading` chỉ có 3.3 trang khác nhau so với 3.7 của `fixed`. Đây là lý do cả hai cùng trượt ở các câu multi-hop/cross-component (q09, q10, q18): trang thứ hai không có chỗ trong top-6.

**Vì sao breadcrumb và tokenizer tách `camelCase` giúp BM25?**

- *Breadcrumb:* mỗi chunk được gắn thêm tên trang và đường dẫn heading, ví dụ `PDF Export > Dependencies`. Các từ khóa chủ đề vốn chỉ có ở tiêu đề nay xuất hiện trong mọi chunk của section. Chunk lại ngắn nên mỗi lần trùng có trọng số tf/độ dài cao hơn. Một đoạn như "None." vẫn match được câu hỏi về PDF dependency.
- *Tokenizer:* câu hỏi viết bằng ngôn ngữ tự nhiên ("check WebGL support"), còn tài liệu viết bằng tên API (`GraphNexus.webGLSupport()`). Tokenizer sinh cả `graphnexus.webglsupport`, `webglsupport` lẫn `web`, `gl`, `support`, nên hai cách viết khớp được với nhau. Khi người dùng gõ đúng tên symbol, token nguyên khối (`webglsupport`) hiếm nên có IDF cao, đẩy đúng trang lên đầu.

## 3. Agentic loop

Chạy với `deepseek-flash` (non-thinking) cho cả judge và generator, `max_steps=4`, search ban đầu lấy k=4 chunk.

| Câu | Số bước | Chuỗi hành động | Dừng vì |
|---|---|---|---|
| q01 (WebGL support) | 1 | `answer()` | Judge thấy đủ ngay: chunk `WebGL > How to check…` có `GraphNexus.webGLSupport()` |
| Câu tự đặt: "What should I read after the Timeline getting started guide, and what does that next page cover?" | 3 | `follow_links(timeline-js-getting-started)` → `open_page(timeline-js-updating)` → `answer()` | Đủ sau khi mở trang *next* tìm được qua link |
| q24 (giá license) | 3 | `search(…pricing per developer seat)` → `search(…pricing developer seat commercial edition)` → `search(…licensing cost per developer)` | **Kẹt**: lần search thứ 3 không thêm chunk mới (`added=0`) → generator trả "The documentation does not cover this." |
| q25 (Svelte) | 4 | 3 × `search(Svelte …)` → `open_page(installing-graph-nexus)` | **Hết ngân sách** (`sufficient=False`) → cũng trả "does not cover this" |

Trên 25 câu, judge chọn `answer` ngay bước 1 ở 21 câu. Chỉ q02 (4 bước), q07 (3 bước), q24 và q25 là đi thêm bước. Không câu nào trong bộ đề kích hoạt `follow_links`, nên ví dụ `follow_links` ở trên phải dùng câu tự đặt.

**Chi phí so với flat** (trung bình / câu, 25 câu):

| | LLM calls | token in | token out | latency (s) |
|---|---|---|---|---|
| flat | 1.0 | 1 028 | 93 | 1.4 |
| agentic | 2.4 | 2 376 | 128 | 3.0 |

Agentic tốn thêm khoảng 1.4 lời gọi LLM, gấp khoảng 2.3 lần token vào và khoảng 2.1 lần latency. Phần lớn chi phí thêm nằm ở các câu không trả lời được: q25 tốn 5 lời gọi và 6 893 token vào, gần gấp 7 lần flat.

**Nhận xét.**
- **Gold-page recall@pages:** agentic 0.920, flat 0.935, tức agentic thấp hơn flat. Lý do là judge của `deepseek-flash` dễ dãi: chấp nhận "sufficient" khi mới có một nửa bằng chứng.
- **q09, q10:** dừng sớm nhưng hợp lý, vì một trang (`basics-map-mode`, `features-3d-view`) đã chứa đủ ý trả lời.
- **q11 là lỗi thật:** judge thấy PDFKit trên trang `third-party-libraries` nên kết luận đủ, không đi tìm trang `features-pdf-export` (trang nói ngược lại). Kết quả là câu trả lời "Yes, PDFKit" bỏ mất mâu thuẫn. Flat (k=6) lại có cả 3 trang gold.
- **Bật thinking cũng không đổi kết quả:** thử `DEEPSEEK_THINKING=enabled` trên q06, q09, q10, q11, q18, q23, judge vẫn dừng ở bước 1 với recall như cũ.
- **Điểm agentic làm tốt:** từ chối đúng ở cả q24 và q25 (flat cũng vậy) và ghi lại được tín hiệu `sufficient=False` để có thể *selective generation*.
- **Hướng cải thiện rẻ hơn thêm embedding** (đúng tinh thần Pi-Serini): tăng `k` của search ban đầu từ 4 lên 6 hoặc hơn, và viết prompt judge chặt hơn cho câu dạng "does X need Y".

## 4. Compiled wiki

Wiki gồm 22 bài theo chủ đề và 16 trang trùng (đúng 16 cặp `timeline-react-*` → `timeline-js-*` đã đếm ở mục 1). `_lint.md` có 24 dòng, trong đó 19 dòng chứa `CONFLICT`. Năm dòng còn lại chỉ là câu kiểu "None found" có chữ *conflict*, nhưng vẫn bị `build()` gom vào lint vì nó lọc mọi dòng có chữ "conflict".

**Mâu thuẫn thật, đã kiểm tra trên trang gốc:**
- **PDF export** (dòng trích nguyên văn, bài `export`): *"CONFLICT: The PDF writer is built into Nexus so no extra dependency needs to be installed, imported or loaded [graph-nexus-features-pdf-export] vs using PDF chart export requires importing PDFKit and optionally SVG-to-PDFKit as third-party plugins [graph-nexus-about-security]…"* Đúng: `features-pdf-export.md:20` ghi *"None. The PDF writer is built into Nexus…"*; `about-security.md:27` ghi *"Using PDF chart export requires importing PDFKit…"*; `integrations-third-party-libraries.md:25` ghi *"PDF export uses PDFKit…"*. Đây chính là mâu thuẫn của q11.
- **Obfuscation** (`build-typescript`, `dependencies-security`): `best-practices-obfuscation-requirements` bắt buộc che mã nguồn, file phải lớn hơn ít nhất 20%, không deploy source map. Ngược lại `timeline-js-obfuscation-requirements.md:12` ghi *"ships readable ES-module source and does not require obfuscation…"*. Đúng là mâu thuẫn, dù có thể hai trang nói về hai sản phẩm khác nhau (SDK chính và Timeline).
- **Leaflet** (`dependencies-security`): `site.md:94` ghi Leaflet *"ships inside the package and loads only when you switch a chart to a map"*. Trong khi đó `basics-map-mode.md:22` ghi *"you need to load Leaflet.js into the page"* và `about-security` ghi *"requires importing Leaflet"*. Đúng.
- **Chữ hoa** `'lensScrollbar'` (`targetType`) và `'lensScrollBar'` (`dragType`) trong `timeline-js-migration.md:41-42`: lệch thật, nhưng rất nhỏ.

**Dương tính giả hoặc quá yếu (không tính là mâu thuẫn):**
- `troubleshooting`: callback bị deprecate nhưng *"still be able to use callbacks for the full lifecycle of Nexus 7.x"*, nên không mâu thuẫn.
- `rendering-performance`: mặc định 'auto' và mặc định WebGL. 'auto' chọn WebGL khi có thể, nên không mâu thuẫn.
- `combos`, `map-mode` (tile wrapping), `graph-analysis`: so một trang có nhắc với một trang không nhắc tới. Thiếu thông tin không phải là mâu thuẫn.
- `getting-started` (tên biến global UMD trước/sau 6.10): khác phiên bản, không phải mâu thuẫn.

Tóm lại, khoảng 4 mâu thuẫn thật nằm trong 19 dòng `CONFLICT`. Mâu thuẫn quan trọng nhất (PDF) xuất hiện ở 2 bài wiki, và nhờ đó `wiki` là hệ thống duy nhất được 1 điểm ở q11 (mục 7). Ví dụ `--ask "Does PDF export in Nexus require any third-party library?"` trả về *"The sources contradict each other on this…"*, có trích cả hai phía.

**Chi phí index wiki** (`out/index_costs.json`): 122 lời gọi (100 fast cho ghi chú trang mới + 22 strong để biên dịch; 10 trang ghi chú đã có từ lần chạy thử `--limit 10`), 203 891 token vào / 61 904 token ra, 386 s thời gian LLM, **$0.1355**.

## 5. Knowledge graph

Graph đầy đủ có **1 170 node và 4 543 cạnh**. Theo lớp: deterministic 1 242 cạnh, llm 995, derived 2 306. Riêng lớp (a) và (c) khi chạy `--no-llm` cho 398 node / 1 398 cạnh.

| Loại node / quan hệ | Số lượng | Lớp |
|---|---|---|
| Node Symbol / Page / Section / Object | 266 / 110 / 11 / 11 | deterministic |
| Node Feature / Option / Value / Method / Library / Component / Event / Mode | 200 / 174 / 122 / 72 / 65 / 63 / 40 / 36 | llm |
| `MENTIONS` / `LINKS_TO` / `MEMBER_OF` / `IN_SECTION` / `NEXT` | 434 / 347 / 256 / 110 / 95 | deterministic |
| `REQUIRES` / `CONFIGURED_BY` / `PART_OF` / `DEFAULT_IS` / `ALTERNATIVE_TO` / `IGNORES` / `INCOMPATIBLE_WITH` / `REPLACED_BY` | 319 / 231 / 175 / 81 / 60 / 55 / 45 / 29 | llm (tổng 995) |
| `MENTIONED_IN` / `RELATED` | 1 388 / 918 | derived |

Chi phí lớp LLM: 110 lời gọi strong, 118 855 / 61 143 token, **$0.109**.

- **Tỉ lệ triple bị loại:** sai ontology **0%**, sai evidence **0%** (995/995 triple được giữ, `out/triple_stats.jsonl`). Không có node nào phải ép kiểu về Feature. `deepseek-flash` tuân thủ ontology hoàn toàn, nên bộ lọc không loại được gì. Bộ lọc evidence cũng quá lỏng (xem triple sai bên dưới).
- **3 triple hữu ích nhất:**
  1. `map mode -[IGNORES]-> view3d` — *"Map mode is always 2D: `view3d` is ignored while a map is shown."* [features-3d-view], trả lời trực tiếp q10.
  2. `combos -[INCOMPATIBLE_WITH]-> map mode` — *"You can't open combos in map mode."* [basics-map-mode], cho q09.
  3. `PDF chart export -[REQUIRES]-> PDFKit` [about-security] đặt cạnh `PDF export -[REQUIRES]-> chart.export` [features-pdf-export]. Trên graph, hai phía của mâu thuẫn q11 nằm cạnh nhau quanh node `pdf export`.
- **1 triple sai lọt qua bộ lọc:** `3D View -[REQUIRES]-> WebGL` [graph-nexus], evidence *"Third Party Integrations ... WebGL"*. Đây chỉ là chuỗi menu điều hướng, không nói gì về quan hệ phụ thuộc. Nó lọt vì `evidence_ok` chấp nhận khi ≥ 70% số từ của trích dẫn có trong trang: cả bốn từ "third", "party", "integrations", "webgl" đều có mặt, dù không đứng liền nhau. Một lỗi tương tự là `neighbours -[REQUIRES]-> self links` (trang gốc chỉ nói "includes self links"): evidence đúng nhưng chọn sai quan hệ, bộ lọc không bắt được loại lỗi này.

## 6. GraphRAG

- **q11, các trang lọt vào subgraph:**
  - **Seed:** `ent:pdf export`, `ent:library`, `ent:nexus` và 3 trang BM25 (`integrations-third-party-libraries`, `about-security`, `basics-architecture`).
  - **Subgraph 2 bước:** 256 node, 538 cạnh, chạm tới **64/110 trang**, có cả 3 trang gold.
  - **Context đưa vào generator** (6 trang): `features-pdf-export`, `graph-nexus`, `about-security`, `integrations-third-party-libraries`, `basics-architecture`, `basics-loading-data`. Có đủ 3/3 trang gold.
  - **Top-6 của flat:** `integrations-third-party-libraries`, `about-security`, `basics-architecture`, `graph-nexus`, `features-chart-export`, `features-pdf-export`. Cũng 3/3 gold; hai bên chỉ khác nhau một trang.
  - Dù có đủ hai phía, cả graph lẫn flat đều trả lời "Yes, PDFKit…" mà không nêu mâu thuẫn (0.5 điểm). Vấn đề nằm ở generator, không phải ở retrieval.
  - Seed `ent:library` và `ent:nexus` là nhiễu: nhãn quá chung chung nhưng vẫn khớp từ trong câu hỏi.
- **Bỏ hub cut-off** (`HUB_DEGREE` = ∞): subgraph tăng lên **500 node / 1 361 cạnh** và chạm tới **97/110 trang** (gần như cả corpus). Context lại *giữ nguyên y hệt*, vì `textualize` chỉ giữ top 40 fact theo `_edge_score` và top 6 trang, nên câu trả lời không đổi. Hub cut-off không giúp tăng chất lượng ở câu này, nhưng giữ subgraph nhỏ gấp đôi. Nếu bộ xếp hạng fact kém hơn, các node hub như `page:site` và `obj:Chart` sẽ tràn vào context.
- **Lưu ý về độ ổn định:** với câu "Can I use the 3D view together with map mode?", fact `map mode -[IGNORES]-> view3d` đứng đầu context. Lần gọi đầu, `deepseek-flash` lại trả "does not cover this"; gọi lại với cùng context thì trả đúng. Generator không ổn định giữa các lần gọi, nên một lần chạy (có cache) chưa đủ để kết luận chắc chắn.

## 7. Benchmark

Dán bảng chính từ `out/benchmark.md`:

25 câu · generator = judge = `deepseek-flash` · giá $0.30 / $1.20 per 1M token (giá peak thật của DeepSeek, cho cả hai tier).

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---|---|---|---|---|---|---|
| closed_book | 24% | 0% | 1.57 | 1.0 | 45 / 77 | 0.0001 | 0 |
| flat | 96% | 93% | 1.41 | 1.0 | 1028 / 93 | 0.0004 | 0 |
| agentic | **98%** | 92% | 3.01 | 2.4 | 2376 / 128 | 0.0009 | 0 |
| wiki | 76% | 98% | 1.29 | 1.0 | 2893 / 71 | 0.0010 | 0 |
| graph | 84% | 83% | 1.46 | 1.0 | 2530 / 71 | 0.0008 | 0 |
| hybrid | 92% | 98% | 1.46 | 1.0 | 2708 / 83 | 0.0009 | 0 |

| type | closed_book | flat | agentic | wiki | graph | hybrid |
|---|---|---|---|---|---|---|
| aggregation (n=2) | 0% | 75% | **100%** | 75% | 75% | 75% |
| conflict (n=1) | 50% | 50% | 50% | **100%** | 50% | 50% |
| cross_component (n=3) | 17% | 100% | 100% | 33% | 67% | 100% |
| multi_hop (n=4) | 38% | 100% | 100% | 88% | 88% | 88% |
| single_hop (n=13) | 19% | 100% | 100% | 77% | 88% | 96% |
| unanswerable (n=2) | 50% | 100% | 100% | 100% | 100% | 100% |

Chi phí index một lần: wiki $0.1355 (122 lời gọi), graph $0.109 (110 lời gọi). Bảng điểm từng câu nằm trong `out/benchmark.md`.

1. **Hệ thống thắng theo loại câu:**
   - **single_hop, multi_hop, cross_component, unanswerable:** flat và agentic hoà nhau ở 100%. Với 25 câu này, BM25 + heading chunk với k=6 đã đủ.
   - **aggregation:** agentic thắng nhờ q07. Judge gọi thêm `search(centrality … link direction)` rồi `open_page(features-graph-centrality)`, lấy được phần còn thiếu nên đạt 1.0; các hệ thống khác chỉ được 0.5.
   - **conflict:** chỉ **wiki** được 1 điểm ở q11, vì bước compile đã đặt facts của `features-pdf-export` và `about-security` cạnh nhau rồi viết sẵn dòng `CONFLICT:`. Generator chỉ cần chép lại. Các hệ thống còn lại đều có đủ 2–3 trang gold trong context nhưng vẫn chọn một phía ("Yes, PDFKit").
   - **wiki thua nặng ở cross_component (33%):** q09 và q10 bị 0 điểm vì bài wiki tóm tắt mất chi tiết. Ví dụ q04 ("default arrangement… circular combo") được trả "does not cover this". Ghi chú của trang `basics-combos` bị giới hạn 10 fact và không có fact nào về "lens / grid", nên chi tiết này mất ngay từ bước enrich.
2. **Recall có giải thích được accuracy không?** Chỉ một phần. Recall giải thích được closed_book (0% → 24%) và graph (83% recall, thấp nhất trong các hệ thống có retrieval). Nhưng **wiki có recall cao nhất (98%) mà accuracy chỉ 76%**. Recall của wiki đếm các slug được *trích dẫn* trong bài wiki, không có nghĩa là chi tiết cần thiết còn trong bài. q04, q09 và q19 có recall 1.0 nhưng điểm 0. Các trường hợp recall 1.0 mà vẫn sai khác: q11 ở flat, graph và hybrid (đủ cả 3 trang nhưng không nêu mâu thuẫn), q07 ở flat, wiki, graph và hybrid.
3. **Điểm hoà vốn.** Cách tính: chi phí index ÷ (chi phí/câu của hệ thống so sánh − chi phí/câu của wiki hoặc graph). Chi phí/câu thực đo: flat $0.000420, agentic $0.000866, graph $0.000843, wiki $0.000952.
   - **So với flat: không bao giờ hoà vốn.** Wiki và graph đưa *nhiều* token hơn vào context (khoảng 2 500–2 900 so với 1 028), nên mỗi câu đắt hơn flat $0.0004–0.0005.
   - **So với agentic:** wiki cũng không bao giờ hoà vốn (đắt hơn $0.00009/câu). Graph rẻ hơn $0.000023/câu, nên cần 0.109 / 0.000023 ≈ **4 700 câu** mới bù được chi phí index.
   - Ở corpus và giá này, giá trị của wiki nằm ở *chất lượng* (phát hiện mâu thuẫn), không nằm ở tiết kiệm chi phí.
4. **Kiểm tra tay 5 câu: đồng ý với judge 4/5.**
   - wiki q04 = 0: đồng ý, trả "does not cover" là sai.
   - graph q14 = 0: đồng ý, cũng sai vì từ chối.
   - hybrid q17 = 0.5: đồng ý, không xác nhận aggregate links đang ở beta.
   - flat q11 = 0.5: đồng ý, chọn một phía mà không nêu mâu thuẫn.
   - closed_book q23 = 1: **không đồng ý**. Câu trả lời mô tả cách xếp "circle (ring)", không phải "lens", nhưng judge diễn giải thành "lens/ring" và cho 1. Đúng ra chỉ nên 0.5.

   **Thiên lệch có thể có:** judge cùng model với generator nên có thể *tự ưu tiên* câu văn giống cách nó viết (Panickssery et al. 2024) và dễ dãi với câu trả lời dài, nghe hợp lý (Zheng et al. 2023). Ca q23 là đúng kiểu này: closed_book bịa một mô tả nghe hợp lý mà vẫn được điểm tối đa. Accuracy 24% của closed_book vì thế có thể bị đánh giá cao.
5. **Bootstrap 95%** (1 000 lần lấy mẫu lại 25 câu, seed 0):

   | So sánh | Chênh lệch accuracy | Khoảng tin cậy 95% |
   |---|---|---|
   | agentic − flat | +2 điểm | [0, +6] |
   | flat − hybrid | +4 điểm | [0, +10] |
   | flat − graph | +12 điểm | [+2, +24] |
   | flat − wiki | +20 điểm | [+6, +36] |
   | hybrid − graph | +8 điểm | [−2, +20] |
   | graph − wiki | +8 điểm | [−12, +28] |
   | flat − closed_book | +72 điểm | [+58, +84] |

   Chỉ có đủ bằng chứng rằng flat hơn graph, hơn wiki và hơn closed_book. Agentic − flat và flat − hybrid có cận dưới đúng bằng 0, tức là chưa phân biệt được: chênh lệch dưới khoảng 6–10 điểm % là chưa có ý nghĩa với 25 câu.

**Giới hạn của kết quả:**
- Chỉ 25 câu, chạy 1 lần; mọi lời gọi đều cache nên chạy lại vẫn ra đúng mẫu đó.
- Generator không ổn định giữa các lần gọi (xem mục 6).
- Judge cùng model với generator và chưa được hiệu chỉnh: 4/5 đồng ý trên một mẫu tay rất nhỏ.
- Giá là giá thật của DeepSeek nhưng dùng mức peak, nên nếu chạy ngoài giờ cao điểm thì chi phí thực chỉ bằng một nửa.
- Latency của flat và agentic là latency gốc được phát lại từ cache (chạy lần đầu ở Part 3).
- Gold page chỉ là một nhãn: có câu (q09, q10) mà một trang không phải gold đã đủ để trả lời.

## 8. Khuyến nghị

> *"Với một bộ tài liệu SDK thật của công ty, tôi sẽ chọn **flat RAG (BM25 + heading chunk) làm mặc định, cộng một compiled wiki chạy offline làm bước lint mâu thuẫn**, vì…"*

Flat đạt 96% accuracy với chi phí thấp nhất ($0.0004/câu, 1 lời gọi, 1.4 s). Agentic chỉ hơn 2 điểm (khoảng tin cậy [0, +6]) nhưng tốn gấp 2.4 lần số lời gọi và gấp 2 lần latency, nên chỉ đáng dùng như đường dự phòng cho câu tổng hợp (q07). Wiki và graph không bao giờ hoà vốn so với flat về chi phí, và kém flat có ý nghĩa thống kê (−20 và −12 điểm). Tuy vậy, wiki là hệ thống duy nhất phát hiện được mâu thuẫn PDF (q11) và tìm ra 3 mâu thuẫn thật khác (obfuscation, Leaflet, lensScrollbar). Lợi ích này có giá trị cho *đội viết tài liệu* hơn là cho từng câu hỏi. Vì vậy tôi sẽ chạy wiki/lint định kỳ ($0.14 một lần) để sửa tài liệu, và nếu cần thì đưa dòng `CONFLICT:` liên quan vào context của flat. Trước khi bỏ tiền vào embedding hoặc GraphRAG, tôi sẽ thử tăng `k` và làm judge của agentic chặt hơn, đúng tinh thần Pi-Serini.
