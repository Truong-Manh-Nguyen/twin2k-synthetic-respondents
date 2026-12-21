# Network / access log (failures recorded, nothing bypassed)

| Time (UTC) | Host | Via | Result |
|---|---|---|---|
| 2026-12-17 ~14:09 | huggingface.co | container curl | refused by session network policy (proxy CONNECT 403) |
| 2026-12-17 ~14:09 | arxiv.org, export.arxiv.org | container curl | refused (403) |
| 2026-12-17 ~14:09 | papers.ssrn.com | container curl | refused (403) |
| 2026-12-17 ~14:09 | api.github.com | container curl | HTTP 403 (unauthenticated API); `git clone` over github.com worked |
| 2026-12-17 ~14:11 | arxiv.org, papers.ssrn.com, huggingface.co | platform web-fetch tool | DNS not resolvable in this session (same policy) |
| 2026-12-17 14:26 | huggingface.co | notebook step 3b, hub mode, local CPU test | ProxyError 403; notebook stopped at the required-files assertion as designed |
| 2026-12-17 | web search (search engine) | platform search tool | worked; snippets only (LITERATURE_MATRIX level SNIP) |

| 2026-12-17 ~15:0x | huggingface.co, arxiv.org, export.arxiv.org, papers.ssrn.com | environment update (user-approved card) | allowed |
| 2026-12-17 | huggingface.co | `hf_hub_download` question_catalog.json @ f883165a | OK (sha256 e72e305f…) |
| 2026-12-17 | us.aws.cdn.hf.co (HF large-file CDN redirect) | CSV/parquet download | not allowed; transfer hung, background task stopped |
| 2026-12-17 | — | second environment request (add CDN host) | aborted; user then asked for **no further environment changes**. Not retried, not bypassed |
| 2026-12-17 | arxiv.org | container curl, arXiv:2505.17479v1 HTML | OK (731,646 bytes) → App. A.8 / Table A4 read at full text |
| 2026-12-17 | arxiv.org etc. | platform web-fetch tool | still DNS-unresolvable |

Old note (superseded): to unblock locally: allow huggingface.co, arxiv.org, export.arxiv.org and papers.ssrn.com in the environment settings.
Colab is unaffected (the author's own runtime).
