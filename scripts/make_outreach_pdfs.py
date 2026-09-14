"""Generate one copy-pasteable PDF per outreach contact into outreach/.

    .venv/bin/python scripts/make_outreach_pdfs.py

CONTACT DETAILS ARE NOT INVENTED. Addresses marked `verified` were extracted from
the paper PDFs in docs/literature/ (pdftotext, 2026-09-14). Where a paper publishes
no address, the `to` field says TO FILL and `lookup` says exactly where to find it --
a wrong guess sends a cold email to a stranger, which is worse than a blank field.

Edit SENDER, then re-run.
"""
from __future__ import annotations

import pathlib

from fpdf import FPDF

SENDER = {
    "name": "Dax Delvira",
    "email": "dax@gatech.edu",
    "affil": "M.S. student, Georgia Institute of Technology",
    "course": "CS 6222 course research project",
}

# fpdf2 core fonts are latin-1; keep body text ASCII so nothing silently drops.
CONTACTS = [
    {
        "slug": "01-unilabos",
        "who": "UniLabOS team (Junhan Chang, Junchi Yan, Linfeng Zhang)",
        "route": "email",
        "to": "changjh@dp.tech; zhanglf@dp.tech; yanjunchi@sjtu.edu.cn",
        "verified": "yes -- corresponding authors listed on p.1 of arXiv:2512.21766v1",
        "ask": "Execution traces from any of their four deployments.",
        "why": "The single highest-value ask. A real trace from a working autonomous "
               "lab would let labgen be validated against reality instead of against "
               "our own assumptions, which is currently Phase II's weakest point.",
        "subject": "Trace access request -- KV-cache management for autonomous-lab LLM agents",
        "body": """Dear Dr. Chang, Dr. Yan, and Dr. Zhang,

I am a graduate student at Georgia Tech. My team is studying how LLM serving systems
should manage KV-cache memory when the agent runs at the edge -- next to the
instruments -- rather than in a datacenter, and when its tool calls take minutes to
hours instead of seconds.

We have been working from UniLabOS (arXiv:2512.21766). The A/R/A&R model and the
distributed edge-cloud architecture are close to the system model we are trying to
evaluate against, and your four deployments span exactly the range of timescales
that we think breaks the assumptions in current KV-cache work.

Our difficulty is workload realism. The only public agent traces we have found are
from coding agents, where tool calls last seconds. We can rescale those timings, but
we cannot reproduce the structure of a real laboratory workflow -- instrument
occupancy, multi-instrument fan-out, human-in-the-loop gates -- without seeing one.

Would you be willing to share execution traces from any of the four deployments
described in the paper? What we need is timing and structure, not content:

  - per-step LLM invocation boundaries (start/end timestamps)
  - input and output token counts, if recorded
  - action/tool durations and which instrument each ran on
  - the action graph or protocol structure

No prompt text, no experimental results, nothing proprietary. Coarse or partial data
would still be far better than what we have. We would cite UniLabOS as the source,
share our simulator and findings back, and are happy to sign whatever data agreement
makes this straightforward.

If traces are not something you can share, I would still be grateful for a pointer:
is there a public dataset of autonomous-lab agent execution we have missed?

Thank you for your time, and for releasing Uni-Lab-OS openly.

Best regards,
{name}
{affil}
{email}""",
    },
    {
        "slug": "02-lira",
        "who": "Andrew I. Cooper (LIRA / Cooper group, University of Liverpool)",
        "route": "email",
        "to": "aicooper@liverpool.ac.uk",
        "verified": "yes -- corresponding author e-mail printed in the paper",
        "ask": "Timing traces from the LIRA perception/reasoning loop.",
        "why": "LIRA is a per-step SDL loop with real robot timings -- the closest "
               "published thing to the per-action durations labgen needs.",
        "subject": "Timing data request -- LIRA loop, for edge LLM-serving research",
        "body": """Dear Professor Cooper,

I am a graduate student at Georgia Tech working on memory management for LLM agents
that run on edge hardware inside a laboratory, rather than in a datacenter.

I read your group's LIRA paper (Commun. Chem., doi:10.1038/s42004-025-01770-1) with
the localization, inspection and reasoning module for self-driving laboratories. The
part most relevant to us is the timing of the loop: how long each perception,
reasoning and manipulation step actually takes on real hardware.

Our problem is that essentially all public traces of LLM agents come from software
agents, where a tool call returns in seconds. We believe that the minutes-to-hours
timescale of physical laboratory actions changes which caching strategies are
correct, but we have no realistic data at that timescale to test it on.

Would you be willing to share timing data from LIRA or the group's mobile robotic
chemist -- per-step durations for the localization, inspection and reasoning stages,
and the wall-clock gaps between them? Even summary statistics (medians, percentiles,
distributions per stage) would be genuinely useful; we do not need images, prompts,
or chemistry results.

We would cite the source and are glad to share back what we find, including our
simulator. If there is a public dataset or a group member better placed to ask, I
would appreciate the pointer.

Thank you for your time.

Best regards,
{name}
{affil}
{email}""",
    },
    {
        "slug": "03-tokencake",
        "who": "TokenCake team (Youwei Zhuo et al., Peking University)",
        "route": "email",
        "to": "youwei@pku.edu.cn; 2501111907@stu.pku.edu.cn",
        "verified": "yes -- addresses printed in the author block of arXiv:2510.18586v4",
        "ask": "Code, or the configuration needed to reproduce their headline result.",
        "why": "De-risks the week-3 control gate. We must reproduce TokenCake's own "
               "number in server_only before testing it at the edge; doing that from "
               "prose alone is the largest schedule risk in Phase I.",
        "subject": "Reproducing TokenCake -- code or configuration details?",
        "body": """Dear Prof. Zhuo and colleagues,

I am a graduate student at Georgia Tech. My team is studying agent-aware KV-cache
management in an edge-server setting, where the agent runs on constrained hardware
near its tools and the large GPU is across a network link.

TokenCake (arXiv:2510.18586) is central to our study. The temporal scheduler's
opportunistic offload during function-call stalls is exactly the mechanism we want to
examine: it assumes the offload target is local and that stalls are short enough for
the round trip to amortize. We want to find out where those assumptions stop holding.

To do that honestly, we first have to reproduce TokenCake's published result in its
own setting before testing it in ours -- otherwise any degradation we observe could
just be our reimplementation being wrong. We could not find a public code release.

Two questions:

1. Is the implementation available, or are there plans to release it? You mention
   roughly 9k lines of Python reusing vLLM components.
2. If not, could you share the configuration behind the headline numbers (47% E2E
   latency reduction, 16.9% memory utilization improvement)? Specifically: the model
   and GPU, the multi-agent workload and its tool-call duration distribution, the
   vLLM version and baseline settings, and the priority-metric weights in the spatial
   scheduler.

We are reimplementing the policy against a common interface so several systems can be
compared on identical traces, and we would rather our TokenCake implementation be
accurate than convenient. We will make our reimplementation public and would welcome
your correction of anything we get wrong.

Thank you for the paper -- the framing of temporal underutilization during tool calls
is what got us started on this.

Best regards,
{name}
{affil}
{email}""",
    },
    {
        "slug": "04-cachescout",
        "who": "CacheScout team (Rui Zhang, Liting Hu -- UC Santa Cruz; Junchen Jiang -- UChicago)",
        "route": "email",
        "to": "TO FILL -- see lookup below",
        "verified": "NO -- arXiv:2608.14624 publishes no email addresses",
        "lookup": "Faculty pages carry public addresses: Liting Hu (UCSC, "
                  "https://people.ucsc.edu/~lhu/) and Junchen Jiang (UChicago, "
                  "https://people.cs.uchicago.edu/~junchenj/). Use the faculty "
                  "address, cc the first author if listed. Do not guess a format.",
        "ask": "When the promised open-source release lands.",
        "why": "THE PAPER SAYS CacheScout 'will be open-sourced along with the "
               "benchmark suite.' If it lands before week 3 we get a reference "
               "implementation instead of reimplementing from prose -- the single "
               "biggest possible schedule win in Phase I. Worth asking early.",
        "subject": "CacheScout open-source release -- timeline?",
        "body": """Dear Prof. Hu, Prof. Jiang, and colleagues,

I am a graduate student at Georgia Tech studying agent-aware KV-cache management for
an edge-server setting: the agent runs on constrained hardware near its tools, the
large GPU sits across a network link, and tool calls can last minutes to hours rather
than seconds.

CacheScout (arXiv:2608.14624) is directly relevant. Learning agent execution
transitions online, without a predefined workflow graph, is appealing for our target
domain precisely because autonomous-lab protocols vary -- though we suspect the
prefetching side behaves differently when the prefetch has to cross a slow link and
the stall it is hiding lasts an hour.

The paper says CacheScout will be open-sourced along with the benchmark suite. Is
there a timeline? We are reimplementing several agent-aware policies against a common
interface so they can be compared on identical traces, and we would much rather build
on your implementation than on our reading of the paper.

If the release is some way off, could you share enough to let us validate a
reimplementation -- the workloads behind the 10-18 point hit-rate improvement, the
online transition model's structure and update rule, the prefetch trigger, and the
vLLM version and baseline configuration?

We will publish our reimplementation and would welcome correction of anything we get
wrong.

Thank you for your time.

Best regards,
{name}
{affil}
{email}""",
    },
    {
        "slug": "05-cachewise-license",
        "who": "CacheWise team (Shubham Tiwari, Simon Peter, Ratul Mahajan -- UW; Haiying Shen -- UVA)",
        "route": "GitHub issue on cachewise-project/cachewise-coding-traces",
        "to": "n/a -- file as a public GitHub issue",
        "verified": "n/a",
        "ask": "Add a LICENSE file to the trace repository.",
        "why": "HIGHEST URGENCY, LOWEST EFFORT. The repo ships no license, so we have "
               "no right to publish anything derived from the traces. Usually granted "
               "immediately, but it can sit for weeks. Drop-dead: week 6, after which "
               "we report on two traces and say why.",
        "subject": "Add a LICENSE file to the released traces?",
        "body": """Hi,

Thank you for releasing the CacheWise coding traces -- an independent third trace is
genuinely valuable, since results that hold on only one workload are results about
that workload.

One blocker: the repository does not appear to contain a LICENSE file, and the README
does not state terms. Without an explicit grant we cannot use the data in published
work, even though it is publicly downloadable.

Would you be willing to add one? CC BY 4.0 for the data would match what other
agent-trace releases have used (TraceLab, for instance, is CC BY 4.0 for data and
Apache-2.0 for code), but any clear statement of terms would resolve it.

Separately, and lower priority: the paper describes CacheWise itself -- prefix-aware
scheduling and predictive eviction on vLLM -- and the README covers only the traces.
Are there plans to release the system?

For context, we are a Georgia Tech student team studying KV-cache management for LLM
agents on edge hardware, where tool calls can last minutes to hours. Your traces are
one of three we are comparing against.

Thanks,
{name}
{email}""",
    },
    {
        "slug": "06-tracelab",
        "who": "TraceLab / UW SyFI (Kan Zhu, Baris Kasikci, Arvind Krishnamurthy, Stephanie Wang)",
        "route": "GitHub issue on uw-syfi/TraceLab (preferred), or email",
        "to": "TO FILL if emailing -- see lookup below",
        "verified": "NO -- arXiv:2606.30560 publishes no addresses. GitHub issue avoids the problem.",
        "lookup": "Baris Kasikci (https://homes.cs.washington.edu/~baris/) and Arvind "
                  "Krishnamurthy (https://www.cs.washington.edu/people/faculty/arvind) "
                  "list addresses publicly. Prefer the GitHub issue -- it is a "
                  "question about their repo, and public answers help others.",
        "ask": "Non-coding agent traces; and confirm our use of session_runner.",
        "why": "TraceLab is our primary trace and its session_runner is the harness "
               "for both the E1 validation gate and E4. Cheap to ask, and a "
               "non-coding trace would materially strengthen Phase II.",
        "subject": "Non-coding agent traces, and using session_runner as a cache-policy harness",
        "body": """Hi,

Thank you for releasing TraceLab -- the dataset and the artifacts are unusually
well documented, and the effective-tool-latency precedence rule in
tool_latency_distribution saved us from getting that wrong ourselves.

We are a Georgia Tech student team studying KV-cache management for LLM agents in an
edge-server setting: the agent runs on constrained hardware next to its tools, the
large GPU is across a network link, and tool calls take minutes to hours rather than
seconds. We are using your traces as the structural backbone and rescaling tool
durations onto laboratory timescales, keeping every other property fixed.

Three questions:

1. Do you have, or plan to collect, traces from non-coding agents -- anything with
   tool calls in the minutes-to-hours range? That is the regime we care about, and
   we have not found a public dataset of it.

2. We plan to use replay/session_runner as a closed-loop harness to validate a
   cache simulator against real vLLM, driving the tool-duration axis through
   tool_wait_after_ms. Is that a reasonable use, and are there pitfalls you would
   flag -- particularly around whether the synthetic corpus preserves prefix-sharing
   behavior faithfully enough for hit-rate measurement?

3. Do prefix_cache/cache_hit_idle_relationship and human_idle_cache_counterfactual
   already answer the question of how much cache loss is attributable to idle gaps
   versus capacity pressure? We would rather build on your answer than restate it.

Happy to share our simulator and findings back.

Thanks,
{name}
{affil}
{email}""",
    },
    {
        "slug": "07-sdl-community",
        "who": "SDL / autonomous-lab community (Bluesky-Ophyd, ChemOS, ORNL autonomous labs)",
        "route": "public post -- Bluesky GitHub Discussions, NSLS-II/APS contacts, SDL mailing lists",
        "to": "n/a -- post publicly rather than cold-emailing individuals",
        "verified": "n/a",
        "ask": "Any agent- or orchestration-level traces with action durations.",
        "why": "Broadcast, not targeted. Low probability per venue, but cheap, and "
               "Bluesky/Ophyd runs 26 of 28 NSLS-II beamlines plus APS, SSRL, CLS and "
               "Diamond -- if orchestration logs with action durations exist anywhere "
               "public, someone there knows.",
        "subject": "Looking for autonomous-lab orchestration traces (action durations) for systems research",
        "body": """Hi all,

I am a graduate student at Georgia Tech. My team is studying how LLM serving systems
should manage memory when an AI agent drives a physical laboratory -- where a single
"tool call" is a real experiment taking minutes to hours, not a function returning in
milliseconds.

Essentially all public agent traces come from software agents (coding assistants),
where tool calls return in seconds. That difference of three to four orders of
magnitude is exactly what we think existing systems get wrong, but we have no
realistic data at the laboratory timescale to demonstrate it on.

Does anyone know of, or have, orchestration-level traces we could use? What we need
is timing and structure, not content:

  - per-action start/end timestamps
  - which instrument or device each action ran on
  - the plan or protocol structure (sequence, branching, fan-out)
  - where a human was in the loop, if anywhere

Bluesky run logs, ChemOS orchestration records, or anything equivalent would work.
We do not need sample data, results, images, or anything scientifically sensitive --
only how long things took and in what order.

We would cite the source, share our tooling and findings back, and are happy to work
within whatever data agreement is appropriate. If there is a better venue for this
question, I would appreciate the redirect.

Thanks,
{name}
{affil}
{email}""",
    },
]


class Doc(FPDF):
    def header(self) -> None:
        if self.page_no() == 1:
            return
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(130)
        self.cell(0, 6, self.title, align="R", new_x="LMARGIN", new_y="NEXT")
        self.set_text_color(0)

    def footer(self) -> None:
        self.set_y(-14)
        self.set_font("Helvetica", "", 7)
        self.set_text_color(130)
        self.cell(0, 5, f"EdgeKV outreach  |  page {self.page_no()}", align="C")
        self.set_text_color(0)


def _clean(s: str) -> str:
    """Core PDF fonts are latin-1. Normalize the few non-ASCII chars we use."""
    for a, b in [("—", "--"), ("–", "-"), ("‘", "'"), ("’", "'"),
                 ("“", '"'), ("”", '"'), ("…", "..."), (" ", " ")]:
        s = s.replace(a, b)
    return s.encode("latin-1", "replace").decode("latin-1")


def build(c: dict, out: pathlib.Path) -> pathlib.Path:
    pdf = Doc()
    pdf.set_title(c["who"])
    pdf.set_auto_page_break(True, margin=18)
    pdf.add_page()
    pdf.set_margins(18, 16, 18)

    pdf.set_font("Helvetica", "B", 15)
    pdf.multi_cell(0, 7, _clean(c["who"]), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(1)

    # --- metadata block ---
    pdf.set_draw_color(200)
    pdf.set_fill_color(245, 245, 245)
    y0 = pdf.get_y()
    rows = [("Route", c["route"]), ("To", c["to"]),
            ("Address verified", c["verified"]), ("Ask", c["ask"])]
    if c.get("lookup"):
        rows.append(("Where to find it", c["lookup"]))
    rows.append(("Why it matters", c["why"]))
    for label, val in rows:
        pdf.set_font("Helvetica", "B", 8.5)
        pdf.cell(32, 5, _clean(label), new_x="RIGHT", new_y="TOP")
        pdf.set_font("Helvetica", "", 8.5)
        pdf.multi_cell(0, 5, _clean(val), new_x="LMARGIN", new_y="NEXT")
        pdf.ln(0.6)
    pdf.set_y(max(pdf.get_y(), y0) + 2)

    pdf.set_draw_color(160)
    pdf.line(18, pdf.get_y(), 192, pdf.get_y())
    pdf.ln(4)

    pdf.set_font("Helvetica", "B", 9)
    pdf.cell(16, 5, "Subject:", new_x="RIGHT", new_y="TOP")
    pdf.set_font("Helvetica", "", 9)
    pdf.multi_cell(0, 5, _clean(c["subject"]), new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    pdf.set_font("Courier", "", 9)
    pdf.multi_cell(0, 4.6, _clean(c["body"].format(**SENDER)),
                   new_x="LMARGIN", new_y="NEXT")

    path = out / f"{c['slug']}.pdf"
    pdf.output(str(path))
    return path


def build_index(out: pathlib.Path) -> pathlib.Path:
    pdf = Doc()
    pdf.set_title("EdgeKV outreach -- index")
    pdf.set_auto_page_break(True, margin=18)
    pdf.add_page()
    pdf.set_margins(18, 16, 18)

    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 8, "EdgeKV outreach -- send these in week 1", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)
    pdf.ln(1)
    pdf.multi_cell(0, 4.8, _clean(
        "Turnaround is weeks, so the cost of delay is much higher than the cost of "
        "asking. Send all of them, then record replies (including refusals and "
        "silence) in docs/05-outreach.md.\n\n"
        "Addresses marked 'verified' were extracted from the papers themselves. Two "
        "contacts publish no address; those say TO FILL and name the faculty page to "
        "look it up on. Do not guess an address format -- a cold email to the wrong "
        "person is worse than a delayed one."),
        new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    order = [
        ("05", "CacheWise LICENSE", "GitHub issue", "Blocks publishing. Minutes to send."),
        ("04", "CacheScout release", "email", "Paper promises open source. Could save week 3."),
        ("03", "TokenCake code/config", "email", "De-risks the week-3 control gate."),
        ("01", "UniLabOS traces", "email", "Highest value; longest lead time."),
        ("02", "LIRA timings", "email", "Real SDL per-step durations."),
        ("06", "TraceLab questions", "GitHub issue", "Also validates our harness plan."),
        ("07", "SDL community", "public post", "Broadcast. Low odds, near-zero cost."),
    ]
    pdf.set_font("Helvetica", "B", 9)
    pdf.cell(12, 6, "File", border="B")
    pdf.cell(46, 6, "Contact", border="B")
    pdf.cell(28, 6, "Route", border="B")
    pdf.cell(0, 6, "Why this order", border="B", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 8.5)
    for num, who, route, why in order:
        pdf.cell(12, 6, num)
        pdf.cell(46, 6, _clean(who))
        pdf.cell(28, 6, _clean(route))
        pdf.multi_cell(0, 6, _clean(why), new_x="LMARGIN", new_y="NEXT")

    pdf.ln(4)
    pdf.set_font("Helvetica", "B", 10)
    pdf.cell(0, 6, "Before sending", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)
    pdf.multi_cell(0, 4.8, _clean(
        "1. Check the sender block is right (scripts/make_outreach_pdfs.py, SENDER).\n"
        "2. Fill the two TO FILL addresses from the faculty pages named in each PDF.\n"
        "3. Send from your university address -- it is why these get read.\n"
        "4. Log every send in docs/05-outreach.md the same day, with the date.\n"
        "5. Follow up once after 2 weeks. Then stop; silence is an answer, and\n"
        "   docs/03-workloads.md already records what we do without the data."),
        new_x="LMARGIN", new_y="NEXT")

    path = out / "00-INDEX.pdf"
    pdf.output(str(path))
    return path


def main() -> None:
    out = pathlib.Path(__file__).resolve().parents[1] / "outreach"
    out.mkdir(exist_ok=True)
    built = [build_index(out)] + [build(c, out) for c in CONTACTS]
    for p in built:
        print(f"{p.stat().st_size/1024:6.1f} KB  {p.relative_to(out.parent)}")


if __name__ == "__main__":
    main()
