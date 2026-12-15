"""How far can a judge be trusted? Compare its verdicts with labels from people.

All functions take two dicts {item id: True/False} and only use the items both labelled.
True means "the source supports the claim".
"""

from __future__ import annotations

import random
from typing import Callable, Mapping

Labels = Mapping[str, bool]


def shared(a: Labels, b: Labels) -> list[str]:
    return sorted(set(a) & set(b))


def agreement(a: Labels, b: Labels) -> float | None:
    """Share of items with the same label. Easy to read, but flattered by luck: if 90%
    of claims are supported, a judge that always says "supported" agrees 90% of the time."""
    ids = shared(a, b)
    return sum(a[i] == b[i] for i in ids) / len(ids) if ids else None


def cohen_kappa(a: Labels, b: Labels) -> float | None:
    """Agreement corrected for luck: (observed - expected by chance) / (1 - expected by chance).

    1 = perfect, 0 = no better than chance, below 0 = worse than chance.
    Rough guide: above 0.8 strong, 0.6 to 0.8 substantial, below 0.4 weak.
    None if both always gave the same single label: then kappa is undefined.
    """
    ids = shared(a, b)
    if not ids:
        return None
    observed = sum(a[i] == b[i] for i in ids) / len(ids)
    yes_a = sum(a[i] for i in ids) / len(ids)
    yes_b = sum(b[i] for i in ids) / len(ids)
    expected = yes_a * yes_b + (1 - yes_a) * (1 - yes_b)
    return None if expected == 1 else (observed - expected) / (1 - expected)


def confusion(judge: Labels, human: Labels) -> dict[str, int]:
    """Counts, from the point of view of catching hallucinations (an unsupported claim)."""
    ids = shared(judge, human)
    return {
        "caught": sum(not human[i] and not judge[i] for i in ids),        # both: unsupported
        "missed": sum(not human[i] and judge[i] for i in ids),            # judge lets a hallucination pass
        "false_alarm": sum(human[i] and not judge[i] for i in ids),       # judge rejects a good claim
        "both_supported": sum(human[i] and judge[i] for i in ids),
    }


def catch_rate(judge: Labels, human: Labels) -> float | None:
    """Of the claims people call unsupported, how many does the judge reject too?
    This is the number that matters for faithfulness: a missed one is a hidden hallucination."""
    c = confusion(judge, human)
    total = c["caught"] + c["missed"]
    return c["caught"] / total if total else None


def bootstrap(
    statistic: Callable[[Labels, Labels], float | None], a: Labels, b: Labels,
    rounds: int = 2000, seed: int = 0,
) -> tuple[float, float] | None:
    """95% interval: recompute the statistic on items drawn again with replacement.

    With 40 items the interval is wide. That is the honest answer, not a bug.
    """
    ids, rng, values = shared(a, b), random.Random(seed), []
    if not ids:
        return None
    for _ in range(rounds):
        sample = [rng.choice(ids) for _ in ids]
        # Keys must be unique, so number the draws.
        value = statistic({n: a[i] for n, i in enumerate(sample)}, {n: b[i] for n, i in enumerate(sample)})
        if value is not None:
            values.append(value)
    if not values:
        return None
    values.sort()
    return values[int(0.025 * len(values))], values[int(0.975 * len(values)) - 1]


def majority(labellers: Mapping[str, Labels]) -> dict[str, bool]:
    """One label per item from several people. Ties are left out: they are genuinely unclear."""
    votes: dict[str, list[bool]] = {}
    for labels in labellers.values():
        for item, value in labels.items():
            votes.setdefault(item, []).append(value)
    return {item: sum(v) > len(v) / 2 for item, v in votes.items() if sum(v) * 2 != len(v)}
