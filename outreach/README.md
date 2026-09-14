# Outreach packets

One PDF per contact, fully written and copy-pasteable. **Start with `00-INDEX.pdf`** —
it gives the send order and why.

Regenerate after editing the sender block or any text:

```bash
.venv/bin/python scripts/make_outreach_pdfs.py
```

Content lives in `scripts/make_outreach_pdfs.py`; the PDFs are build output, committed
so nobody has to run anything to read them.

## Addresses are not invented

Marked `verified` = extracted from the paper itself with `pdftotext` on 2026-09-14:

| Contact | Address | Source |
|---|---|---|
| UniLabOS | `changjh@dp.tech`, `zhanglf@dp.tech`, `yanjunchi@sjtu.edu.cn` | corresponding authors, p.1 of arXiv:2512.21766v1 |
| LIRA | `aicooper@liverpool.ac.uk` | corresponding-author line, doi:10.1038/s42004-025-01770-1 |
| TokenCake | `youwei@pku.edu.cn`, `2501111907@stu.pku.edu.cn` | author block, arXiv:2510.18586v4 |

CacheScout and TraceLab publish **no** addresses. Those packets say `TO FILL` and name
the faculty page to look them up on. Do not guess a format — a cold email to the wrong
person is worse than a delayed one. TraceLab has a GitHub-issue route that sidesteps
it entirely; prefer that.

## Send order

1. **`05-cachewise-license`** — blocks publishing, takes minutes, GitHub issue.
2. **`04-cachescout`** — the paper says it *will be* open-sourced. If it lands before
   week 3 we get a reference implementation instead of reimplementing from prose.
3. **`03-tokencake`** — de-risks the week-3 control gate.
4. **`01-unilabos`** — highest value, longest lead time. Send early for that reason.
5. `02-lira`, `06-tracelab`, `07-sdl-community`.

Log every send in `docs/05-outreach.md` the same day. Follow up once at two weeks,
then stop — silence is an answer, and `docs/03-workloads.md` already says what we do
without the data.
