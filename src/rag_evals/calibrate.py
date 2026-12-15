"""Check the judge against people before trusting its scores.

Usage:
    python -m rag_evals.calibrate label --name anil              # you label the claims (free, about 20 minutes)
    python -m rag_evals.calibrate judge                          # the judge labels the same claims (10 calls)
    python -m rag_evals.calibrate judge --prompt naive           # ... with a worse prompt, for comparison
    python -m rag_evals.calibrate judge --repeat 3               # ... three times, to see how stable it is
    python -m rag_evals.calibrate report                         # compare everything (free)
"""

from __future__ import annotations

import argparse
import json
import random
import textwrap
from pathlib import Path
from typing import Callable

from .evaluate import DATA, ROOT, load_dataset
from .evaluate_generation import run_all
from .llm import DEFAULT_MODEL, LLM, ClaudeLLM
from .metrics.agreement import (
    Labels,
    agreement,
    bootstrap,
    catch_rate,
    cohen_kappa,
    confusion,
    majority,
)
from .metrics.generation import VERDICT_SYSTEM, check_claims

LABELS = DATA / "labels"
JUDGES = ROOT / "results" / "judges"

PROMPTS = {
    "branch03": VERDICT_SYSTEM,
    # What many people write first. It never says "use only the source".
    "naive": "For each claim, decide whether it is supported. Return its index, a reason and your verdict.",
}


def load_items(path: Path = DATA / "calibration_set.json") -> list[dict]:
    """Flatten to one item per claim, each with its source."""
    return [{**claim, "source_id": s["source_id"], "source": s["source"]} for s in load_dataset(path) for claim in s["claims"]]


def load_folder(folder: Path) -> dict[str, dict]:
    return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(folder).glob("*.json"))}


def save(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")


# --- 1. People label ------------------------------------------------------------

LABEL_HELP = """\
For each claim, answer one question: does the SOURCE support it?

  y  yes: the source says it, or it follows directly from the source
  n  no: the source contradicts it, or does not say it (even if it is true in the real world)
  s  skip: you cannot decide          q  quit (your answers are saved)
"""


def label(name: str, items: list[dict], ask: Callable[[str], str] = input, folder: Path = LABELS) -> dict[str, bool]:
    """Label in a terminal. Saves after every answer, so you can stop and continue later.

    Each person gets their own order, so that no claim is always seen when tired.
    The judge's verdicts are never shown here: seeing them would bias you.
    """
    path = folder / f"{name}.json"
    labels: dict[str, bool] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    todo = [i for i in items if i["id"] not in labels]
    random.Random(name).shuffle(todo)
    print(LABEL_HELP)
    for n, item in enumerate(todo, 1):
        print(f"\n[{len(labels) + 1}/{len(items)}]  SOURCE\n{textwrap.indent(textwrap.fill(item['source'], 90), '  ')}")
        print(f"\n  CLAIM  {item['claim']}")
        answer = ""
        while answer not in {"y", "n", "s", "q"}:
            answer = ask("  supported? [y/n/s/q] ").strip().lower()
        if answer == "q":
            break
        if answer in {"y", "n"}:
            labels[item["id"]] = answer == "y"
            save(path, labels)
    print(f"\n{len(labels)} of {len(items)} labelled, saved to {path}")
    return labels


# --- 2. The judge labels --------------------------------------------------------

def judge_items(llm: LLM, items: list[dict], system: str, workers: int = 4) -> dict[str, bool]:
    """One call per source with all its claims, exactly as faithfulness calls the judge."""
    groups: dict[str, list[dict]] = {}
    for item in items:
        groups.setdefault(item["source_id"], []).append(item)

    def check(group: dict) -> dict:
        claims = group["items"]
        verdicts = check_claims(llm, [c["claim"] for c in claims], claims[0]["source"], system)
        return {"labels": {c["id"]: v.supported for c, v in zip(claims, verdicts)}}

    results = run_all([{"items": g} for g in groups.values()], check, workers)
    failed = [r["items"][0]["source_id"] for r in results if "error" in r]
    if failed:  # left out, not counted as wrong: an unanswered item says nothing about agreement
        print(f"  no verdicts for sources {failed}")
    return {k: v for r in results if "labels" in r for k, v in r["labels"].items()}


# --- 3. Report ------------------------------------------------------------------

def _fmt(value: float | None) -> str:
    return " n/a" if value is None else f"{value:.2f}"


def _interval(value: tuple[float, float] | None) -> str:
    return "" if value is None else f"[{value[0]:.2f}, {value[1]:.2f}]"


def compare_row(judge: Labels, human: Labels) -> dict:
    return {
        "n": len(set(judge) & set(human)),
        "agreement": agreement(judge, human),
        "kappa": cohen_kappa(judge, human),
        "kappa_95": bootstrap(cohen_kappa, judge, human),
        "catch_rate": catch_rate(judge, human),
        **confusion(judge, human),
    }


def self_agreement(runs: list[Labels]) -> float | None:
    """Mean agreement between every two runs of the same judge. Below 1.0 means noise:
    the same claim gets a different verdict on another day."""
    pairs = [agreement(a, b) for i, a in enumerate(runs) for b in runs[i + 1:]]
    pairs = [p for p in pairs if p is not None]
    return sum(pairs) / len(pairs) if pairs else None


def report(items: list[dict], people: dict[str, Labels], judges: dict[str, dict]) -> dict:
    """Everything the printout shows, as data."""
    reference = majority(people) if len(people) > 1 else next(iter(people.values()), {})
    names = list(people)
    out = {
        "reference": reference,
        "people": {f"{a} vs {b}": compare_row(people[a], people[b]) for i, a in enumerate(names) for b in names[i + 1:]},
        "judges": {},
    }
    for name, data in judges.items():
        runs = data["runs"]
        out["judges"][name] = {**compare_row(runs[0], reference), "self_agreement": self_agreement(runs), "runs": len(runs)}
    return out


def disagreements(items: list[dict], reference: Labels, judges: dict[str, dict]) -> list[tuple[dict, dict[str, bool]]]:
    """Items where at least one judge run differs from people."""
    rows = []
    for item in items:
        if item["id"] not in reference:
            continue
        verdicts = {f"{name}#{n}": run[item["id"]] for name, data in judges.items()
                    for n, run in enumerate(data["runs"], 1) if item["id"] in run}
        if any(v != reference[item["id"]] for v in verdicts.values()):
            rows.append((item, verdicts))
    return rows


def print_report(items: list[dict], people: dict[str, Labels], judges: dict[str, dict]) -> None:
    if not people:
        raise SystemExit(f"No human labels in {LABELS}. Run: python -m rag_evals.calibrate label --name <you>")
    r = report(items, people, judges)
    ref = r["reference"]
    source = "majority of " + ", ".join(people) if len(people) > 1 else next(iter(people))
    print(f"\nReference: {source}. {len(ref)} of {len(items)} claims labelled, {sum(ref.values())} of them supported.")
    if len(people) == 2:
        print("With two people, a tie means the claim is left out. The hardest claims drop out first.")

    if r["people"]:
        print("\nPeople vs people: the best a judge can hope for\n")
        for pair, row in r["people"].items():
            print(f"  {pair}: agreement {_fmt(row['agreement'])}, kappa {_fmt(row['kappa'])} "
                  f"{_interval(row['kappa_95'])}, n = {row['n']}")

    if not judges:
        print(f"\nNo judge results in {JUDGES} yet. Run: python -m rag_evals.calibrate judge")
        return
    print("\nJudges vs people (first run of each judge)\n")
    width = max(len("judge"), *map(len, r["judges"]))
    print(f"{'judge':<{width}} | {'n':>3} | {'agree':>5} | {'kappa':>5} {'95% interval':<14} | "
          f"{'caught':>6} | {'missed':>6} | {'false alarm':>11} | {'same twice':>10}")
    print("-" * (width + 84))
    for name, row in r["judges"].items():
        same = _fmt(row["self_agreement"]) if row["runs"] > 1 else "1 run"
        print(f"{name:<{width}} | {row['n']:>3} | {_fmt(row['agreement']):>5} | {_fmt(row['kappa']):>5} "
              f"{_interval(row['kappa_95']):<14} | {row['caught']:>6} | {row['missed']:>6} | "
              f"{row['false_alarm']:>11} | {same:>10}")
    print("\ncaught / missed = unsupported claims (according to people) that the judge rejected / let pass")

    rows = disagreements(items, ref, judges)
    print(f"\nWhere a judge disagrees with people ({len(rows)} claims). Read these: who is right?\n")
    for item, verdicts in rows:
        people_say = "supported" if ref[item["id"]] else "NOT supported"
        wrong = ", ".join(name for name, v in verdicts.items() if v != ref[item["id"]])
        print(f"  {item['id']} [{item['category']}] people: {people_say}. Disagreeing: {wrong}")
        print(f"      claim:  {item['claim']}\n      source: {item['source']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare the judge with human labels.")
    parser.add_argument("mode", choices=["label", "judge", "report"])
    parser.add_argument("--name", help="label: your name; judge: a name for this judge setup")
    parser.add_argument("--prompt", choices=list(PROMPTS), default="branch03")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    parser.add_argument("--repeat", type=int, default=1, help="judge: run several times to measure stability")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    items = load_items()

    if args.mode == "label":
        if not args.name:
            parser.error("label needs --name")
        label(args.name, items)
    elif args.mode == "judge":
        name = args.name or f"{args.model}-{args.effort}-{args.prompt}"
        llm = ClaudeLLM(args.model, args.effort)
        try:
            runs = [judge_items(llm, items, PROMPTS[args.prompt], args.workers) for _ in range(args.repeat)]
        except TypeError as e:  # what the SDK raises when it finds no credentials
            if "authentication" not in str(e):
                raise
            raise SystemExit("No Claude credentials found. Run `ant auth login` or set ANTHROPIC_API_KEY.") from None
        config = {"model": args.model, "effort": args.effort, "prompt": args.prompt}
        save(JUDGES / f"{name}.json", {"config": config, "runs": runs})
        print(f"{llm.model}: {llm.calls} calls, {llm.input_tokens} input + {llm.output_tokens} output tokens")
        print(f"Saved to {JUDGES / name}.json. Next: python -m rag_evals.calibrate report")
    else:
        print_report(items, load_folder(LABELS), load_folder(JUDGES))


if __name__ == "__main__":
    main()
