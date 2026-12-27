"""Step 11b-2: the comparison's tables and charts, from the saved runs, the judge's grades and the hand corrections.

    uv run python -m evals.compare     # no API call: writes evals/results/tables.md and evals/results/charts/*.png

The judge's files are never edited: evals/results/grade_corrections.json holds every correction with its reason, and the
scores are computed again by the judge's own `score`. Each quality table shows the score before and after.
"""
import json
import random
import sys
from pathlib import Path
from statistics import mean, median

from evals.gemini_judge import GRADES, REFUSALS, Unsupported, Verdict, score
from evals.run_comparison import QUESTIONS, RUNS
from src.core.config import ROOT

RESULTS = ROOT / "evals" / "results"
CORRECTIONS = json.loads((RESULTS / "grade_corrections.json").read_text(encoding="utf-8"))
QUESTION = {q["id"]: q for q in QUESTIONS}
SYSTEMS = {"classic": "Classic RAG", "supervisor": "Multi-agent", "single": "Single agent"}
CATEGORIES = {"documents": "Documents", "sql": "SQL", "web": "Web", "two_sources": "2 sources",
              "three_sources": "3 sources", "unanswerable": "Unanswerable (u01)", "out_of_scope": "Out of scope (o01)"}
WORKER_TOOL = {"research": "search_documents", "data": "query_sql", "web": "web_search"}


def judged(v: Verdict, kind: str, n: int) -> str:
    if kind == "fact":
        return next(f.verdict for f in v.facts if f.fact == n)
    if n in {u.statement for u in v.unsupported}:
        return "unsupported"
    return "no_claim" if n in v.no_claim else "supported"


def corrected(verdict: dict, changes: list[dict]) -> Verdict:
    """A copy of the judge's verdict with the hand corrections."""
    v = Verdict.model_validate(verdict)
    for c in changes:
        kind, n, new = c["kind"], c["n"], c["corrected"]
        if judged(v, kind, n) == new:
            raise ValueError(f"{c['run']} {kind} {n}: the judge already said {new}")
        if kind == "fact":
            next(f for f in v.facts if f.fact == n).verdict = new
            continue
        v.unsupported = [u for u in v.unsupported if u.statement != n]
        v.no_claim = [x for x in v.no_claim if x != n]
        if new == "unsupported":
            v.unsupported.append(Unsupported(statement=n, why=c["reason"]))
        elif new == "no_claim":
            v.no_claim.append(n)
    return v


def load() -> list[dict]:
    """One row per run: what it cost, the judge's scores (before) and the corrected ones (after)."""
    rows, changes = [], CORRECTIONS["corrections"]
    for path in sorted(RUNS.glob("*/*.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        key, q = f"{path.parent.name}/{path.stem}", QUESTION[run["id"]]
        grade = json.loads((GRADES / f"{key}.json").read_text(encoding="utf-8"))
        n, refusal = len(grade["statements"]), q["category"] in REFUSALS
        v = Verdict.model_validate(grade["verdict"])
        usage = run["usage"].values()
        rows.append({
            "key": key, "id": run["id"], "system": run["system"], "config": run["config"], "category": q["category"],
            "complex": q["complex"], "verdict": v, "statements": grade["statements"],
            "before": score(v, n, refusal),
            "after": score(corrected(grade["verdict"], [c for c in changes if c["run"] == key]), n, refusal),
            "time": run["execution_s"], "wait": run["rate_limit_wait_s"], "calls": sum(u["calls"] for u in usage),
            "input": sum(u["input_tokens"] for u in usage), "output": sum(u["output_tokens"] for u in usage),
            "agents": [a for a in run["agents_used"] if a != "supervisor"], "tools": run["tools_used"]})
    if unknown := {c["run"] for c in changes} - {r["key"] for r in rows}:
        raise ValueError(f"corrections of unknown runs: {unknown}")
    return rows


# --- How good the judge is ---

def verdicts(rows: list[dict]) -> list[tuple[str, str, int, str]]:
    return [(r["key"], kind, n, judged(r["verdict"], kind, n)) for r in rows for kind, ns in (
        ("fact", sorted(f.fact for f in r["verdict"].facts)), ("statement", range(1, len(r["statements"]) + 1))) for n in ns]


def sample(rows: list[dict]) -> list[tuple[str, str, int, str]]:
    """The 20 positive verdicts of the review, drawn once (seed 11) before any correction was written."""
    return sorted(random.Random(11).sample([v for v in verdicts(rows) if v[3] in ("present", "supported")], 20))


def judge_table(rows: list[dict]) -> list[str]:
    wrong = {(c["run"], c["kind"], c["n"]) for c in CORRECTIONS["corrections"]}
    everything = verdicts(rows)

    def right(some) -> str:
        ok = sum(v[:3] not in wrong for v in some)
        return f"{ok}/{len(some)} ({ok / len(some):.0%})" if some else "-"
    kinds = [("Facts marked missing, partial or wrong", [v for v in everything if v[3] in ("missing", "partial", "wrong")]),
             ("Statements marked unsupported", [v for v in everything if v[3] == "unsupported"]),
             ("Random sample of 20 positive verdicts", sample(rows)),
             ("All facts marked present", [v for v in everything if v[3] == "present"]),
             ("All statements marked supported", [v for v in everything if v[3] == "supported"]),
             ("All statements marked as no claim", [v for v in everything if v[3] == "no_claim"]),
             ("**All verdicts**", everything)]
    return table(["The judge was right on", *SYSTEMS.values(), "Total"], [
        [name, *(right([v for v in some if v[0].endswith(f"-{s}")]) for s in SYSTEMS), right(some)] for name, some in kinds])


# --- Tables ---

def table(head: list[str], body: list[list]) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(map(str, b)) + " |" for b in body), ""]


def quality(rows: list[dict], when: str = "after") -> float:
    return mean(r[when]["quality"] for r in rows)


def rate(rows: list[dict], when: str = "after") -> str:
    rates = [r[when]["hallucination"] for r in rows if r[when]["claims"]]
    bad, claims = (sum(r[when][k] for r in rows) for k in ("unsupported", "claims"))
    return f"{mean(rates):.0%} ({bad}/{claims} statements, {len(rates)} answer{'s' * (len(rates) > 1)})" if rates else "no claim"


def tokens(rows: list[dict], kind: str) -> str:
    return f"{mean(r[kind] for r in rows):,.0f}"


MEASURES = {
    "Quality (0 to 1)": lambda r: f"**{quality(r):.2f}**",
    "Quality before correction": lambda r: f"{quality(r, 'before'):.2f}",
    "Fully correct answers": lambda r: f"{sum(x['after']['fully_correct'] for x in r)}/{len(r)}",
    "Fully correct before correction": lambda r: f"{sum(x['before']['fully_correct'] for x in r)}/{len(r)}",
    "Hallucination rate": lambda r: f"**{rate(r)}**",
    "Hallucination rate without d03": lambda r: rate([x for x in r if x["id"] != "d03"]),
    "Hallucination rate before correction": lambda r: rate(r, "before"),
    "Answers with no claim (left out of the rate)": lambda r: sum(not x["after"]["claims"] for x in r),
    "Declined, in total": lambda r: sum(x["after"]["declined"] for x in r),
    "Declined a question it should answer (u01 and o01 not counted)": lambda r: sum(x["after"]["declined"] and x["category"] not in REFUSALS for x in r),
    "Relevance (the judge's, 0 to 1)": lambda r: f"{mean(x['after']['relevance'] for x in r):.2f}",
    "Average time without waits": lambda r: f"{mean(x['time'] for x in r):.1f} s",
    "Median time without waits": lambda r: f"{median(x['time'] for x in r):.1f} s",
    "Average rate-limit wait (free Groq plan)": lambda r: f"{mean(x['wait'] for x in r):.1f} s",
    "Input tokens per question": lambda r: tokens(r, "input"),
    "Output tokens per question": lambda r: tokens(r, "output"),
    "LLM calls per question": lambda r: f"{mean(x['calls'] for x in r):.1f}",
}


def compared(groups: list[list[dict]]) -> list[str]:
    return table(["", *SYSTEMS.values()], [[name, *(f(g) for g in groups)] for name, f in MEASURES.items()])


def by_system(rows: list[dict]) -> list[list[dict]]:
    return [[r for r in rows if r["system"] == s] for s in SYSTEMS]


def docs_only(rows: list[dict], refusals: bool = False) -> list[list[dict]]:
    """The 5 document questions, or u01 and o01 (refusals). Classic RAG only has the documents: its full run is its
    documents-only run."""
    ids = {r["id"] for r in rows if r["config"] == "docs_only" and (r["category"] in REFUSALS) == refusals}
    return [[r for r in rows if r["id"] in ids and r["system"] == s
             and r["config"] == ("full" if s == "classic" else "docs_only")] for s in SYSTEMS]


def per_group(rows: list[dict], groups: dict[str, list[str]]) -> list[str]:
    body = []
    for name, ids in groups.items():
        some = by_system([r for r in rows if r["id"] in ids])
        body.append([name, len(ids), *(f"{quality(g):.2f} ({quality(g, 'before'):.2f})" for g in some),
                     *(rate(g) for g in some)])
    names = list(SYSTEMS.values())
    return table(["Questions", "n", *(f"{n}: quality" for n in names), *(f"{n}: hallucination" for n in names)], body)


def routing(r: dict) -> tuple[bool, set[str]]:
    """Every expected tool ran, and which other tools ran. A worker that never called its tool does not count."""
    expected = set(QUESTION[r["id"]]["expected_tools"])
    return expected <= set(r["tools"]), set(r["tools"]) - expected


def routing_tables(full: list[dict]) -> list[str]:
    agents = by_system(full)[1:]
    summary = table(["", "Multi-agent", "Single agent"], [
        ["All the needed tools were used", *(f"{sum(routing(r)[0] for r in g)}/{len(g)}" for g in agents)],
        ["Exactly the needed tools, no other", *(f"{sum(routing(r) == (True, set()) for r in g)}/{len(g)}" for g in agents)],
        ["Right agents called (multi-agent only)", f"{sum(set(QUESTION[r['id']]['expected_agents']) <= set(r['agents']) for r in agents[0])}/{len(agents[0])}", "-"]])
    body = []
    for a, b in zip(*(sorted(g, key=lambda r: list(QUESTION).index(r["id"])) for g in agents), strict=True):
        cells = [f"{'yes' if ok else '**no**'}: {', '.join(r['tools']) or 'none'}" for r in (a, b) for ok, _ in [routing(r)]]
        body.append([a["id"], ", ".join(QUESTION[a["id"]]["expected_tools"]) or "none", ", ".join(a["agents"]) or "none", *cells,
                     f"{a['after']['quality']:.2f}", f"{b['after']['quality']:.2f}"])
    return summary + table(["Question", "Needed tools", "Agents called (multi-agent)", "Multi-agent: right tools?",
                            "Single agent: right tools?", "Multi-agent quality", "Single agent quality"], body)


def refused(groups: list[list[dict]]) -> list[str]:
    return table(["", *SYSTEMS.values()], [[i, *(
        f"{r['after']['quality']:.2f}, {'declined' if r['after']['declined'] else 'answered'}, {r['time']:.1f} s, "
        f"{r['calls']} calls, {r['input'] + r['output']:,} tokens" for g in groups for r in g if r["id"] == i)]
        for i in ("u01", "o01")])


def answers(rows: list[dict]) -> list[str]:
    return table(["Run", "Quality (before)", "Unsupported / claims (before)", "Time", "Wait", "Tokens in / out", "Calls"], [
        [r["key"], f"{r['after']['quality']:.2f} ({r['before']['quality']:.2f})",
         f"{r['after']['unsupported']}/{r['after']['claims']} ({r['before']['unsupported']}/{r['before']['claims']})",
         f"{r['time']:.1f} s", f"{r['wait']:.0f} s", f"{r['input']:,} / {r['output']:,}", r["calls"]] for r in rows])


def report(rows: list[dict]) -> str:
    full = [r for r in rows if r["config"] == "full"]
    ids = {c: [q["id"] for q in QUESTIONS if q["category"] == c] for c in CATEGORIES}
    answerable = [q for q in QUESTIONS if q["category"] not in REFUSALS]
    docs = docs_only(rows)
    extra = {q["id"] for q in answerable if set(q["expected_tools"]) != {"search_documents"}}
    refusal = [r for r in full if r["category"] in REFUSALS]
    return "\n".join([
        "# Comparison tables", "",
        ("Written by `uv run python -m evals.compare`; do not edit. One run per question and system. Scores are after the hand "
        "corrections (`grade_corrections.json`); the judge's own scores are marked \"before\". The hallucination rate is the "
        "share of an answer's statements that are unsupported by the retrieved sources (not the share that is untrue), averaged "
        "over the answers that claim something. In brackets: unsupported statements / all statements, and the number of answers."), "",
        "## The judge, checked by hand", "", *judge_table(rows),
        "## a. Overall, 15 questions", "", *compared(by_system(full)),
        "## b. By category (quality before correction in brackets)", "",
        *per_group(full, {CATEGORIES[c]: i for c, i in ids.items()}),
        "Simple and complex questions, without u01 and o01:", "",
        *per_group(full, {"Simple": [q["id"] for q in answerable if not q["complex"]],
                          "Complex": [q["id"] for q in answerable if q["complex"]]}),
        "u01 and o01, where refusing is the right answer:", "",
        *refused(by_system(refusal)),
        f"## c. Documents only, {len(docs[0])} questions (d01 to d05): the same sources for the 3 systems", "", *compared(docs),
        "The 2 other documents-only questions, u01 and o01, where refusing is the right answer (not in the table above):", "",
        *refused(docs_only(rows, refusals=True)),
        "## d. The 8 questions that need SQL or the web", "", *compared(by_system([r for r in full if r["id"] in extra])),
        "## e. Multi-agent and single agent: the right agents and tools", "", *routing_tables(full),
        "## Every run", "", *answers(rows)])


# --- Charts ---

COLORS = {"classic": "#257de0", "supervisor": "#f47230", "single": "#00b894"}
HATCH = {"classic": "", "supervisor": "///", "single": "..."}  # readable in black and white too


def bars(ax, groups: list[str], values: dict[str, list[float]], label) -> None:
    for i, (system, some) in enumerate(values.items()):
        drawn = ax.bar([x + (i - 1) * 0.27 for x in range(len(groups))], some, 0.25, color=COLORS[system],
                       hatch=HATCH[system], edgecolor="white", linewidth=0, label=SYSTEMS[system])
        ax.bar_label(drawn, [label(v) for v in some], padding=2, fontsize=9, color="#191919")
    ax.set_xticks(range(len(groups)), groups)


def charts(rows: list[dict], folder: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
                         "axes.edgecolor": "#666666", "savefig.dpi": 200, "figure.constrained_layout.use": True})
    folder.mkdir(parents=True, exist_ok=True)
    full = by_system([r for r in rows if r["config"] == "full"])

    fig, ax = plt.subplots(figsize=(9, 4.4))
    counts = {c: sum(q["category"] == c for q in QUESTIONS) for c in CATEGORIES}
    bars(ax, [f"{name.replace(' (', chr(10) + '(')}\nn={counts[c]}" for c, name in CATEGORIES.items()],
         {s: [quality([r for r in g if r["category"] == c]) for c in CATEGORIES] for s, g in zip(SYSTEMS, full, strict=True)},
         lambda v: f"{v:.2f}")
    ax.set(ylim=(0, 1.1), ylabel="Quality (0 to 1)", title="Answer quality by type of question")
    ax.tick_params(axis="x", labelsize=9)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False)
    fig.savefig(folder / "quality_by_category.png")

    fig, ax = plt.subplots(figsize=(6.5, 3))
    drawn = ax.barh(list(SYSTEMS.values()), [mean(r["time"] for r in g) for g in full], 0.55, color=list(COLORS.values()))
    ax.bar_label(drawn, fmt="%.1f s", padding=4)
    ax.invert_yaxis()
    ax.set(xlabel="Seconds per question, rate-limit waits not counted", title="Average time, 15 questions")
    fig.savefig(folder / "average_time.png")

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))  # two scales: output is about 10 times smaller
    for ax, kind in zip(axes, ("input", "output"), strict=True):
        drawn = ax.bar(list(SYSTEMS.values()), [mean(r[kind] for r in g) for g in full], 0.55, color=list(COLORS.values()))
        ax.margins(y=0.12)
        ax.bar_label(drawn, fmt="{:,.0f}", padding=3)
        ax.yaxis.set_major_formatter("{x:,.0f}")
        ax.set(title=f"{kind.capitalize()} tokens per question")
    fig.savefig(folder / "tokens.png")

    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    for name, groups, marker, face in (("15 questions, all sources", full, "o", True), ("5 questions, documents only", docs_only(rows), "s", False)):
        for system, g in zip(SYSTEMS, groups, strict=True):
            x, y = mean(r["input"] + r["output"] for r in g), quality(g)
            ax.scatter(x, y, s=110, marker=marker, color=COLORS[system] if face else "white", edgecolor=COLORS[system], linewidth=2, zorder=3)
            ax.annotate(f"{SYSTEMS[system]} ({y:.2f})", (x, y), xytext=(10, -4), textcoords="offset points", fontsize=10)
        ax.scatter([], [], s=80, marker=marker, color="#666666" if face else "white", edgecolor="#666666", linewidth=2, label=name)
    ax.set(xlim=(0, 23_000), ylim=(0, 1), xlabel="Tokens per question (input + output)", ylabel="Quality (0 to 1)", title="Quality and cost")
    ax.xaxis.set_major_formatter("{x:,.0f}")
    ax.grid(color="#e5e5e5", zorder=0)
    ax.legend(frameon=False, loc="lower right")
    fig.savefig(folder / "quality_vs_tokens.png")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    rows = load()
    text = report(rows)
    (RESULTS / "tables.md").write_text(text, encoding="utf-8", newline="\n")
    charts(rows, RESULTS / "charts")
    print(text)


if __name__ == "__main__":
    main()
