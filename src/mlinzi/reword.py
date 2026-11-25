"""Prepare examples for rewording and check the reworded versions.

Rewording makes generated examples sound less like templates. Any tool can do the
rewording, as long as it writes one JSON object per line with two fields:
``source_id`` (the ``id`` of the original example) and ``text`` (the new text).
Everything else is copied from the original, so labels cannot drift.

Typical use, from the repository root::

    cd data/generated
    python -m mlinzi.reword sample v0.1.jsonl --count 150 --out to-reword.jsonl
    # ... reword the texts in to-reword.jsonl and save them as reworded.jsonl ...
    python -m mlinzi.reword check reworded.jsonl --source v0.1.jsonl --out v0.1-final.jsonl

A reworded example is kept only if it passes every check in :func:`problems`.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from mlinzi.generate import count_word, write_jsonl

#: Long numbers and email addresses. A reworded text must not contain any that
#: the original did not, so rewording cannot add new sensitive details.
NEW_DETAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+|\d{4,}")


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sample(examples: list[dict], count: int, seed: int = 0) -> list[dict]:
    """Choose ``count`` examples, keeping the language mix of the input."""
    by_lang: dict[str, list[dict]] = defaultdict(list)
    for example in examples:
        by_lang[example["lang"]].append(example)
    count = min(count, len(examples))
    # Split the count by language share, giving leftover places to the largest remainders.
    exact = {lang: count * len(group) / len(examples) for lang, group in by_lang.items()}
    shares = {lang: int(x) for lang, x in exact.items()}
    leftover = count - sum(shares.values())
    for lang in sorted(exact, key=lambda k: exact[k] - shares[k], reverse=True)[:leftover]:
        shares[lang] += 1

    rng = random.Random(seed)
    chosen = []
    for lang, group in sorted(by_lang.items()):
        chosen += rng.sample(group, shares[lang])
    rng.shuffle(chosen)
    return [
        {"id": e["id"], "lang": e["lang"], "text": e["text"], "keep": e["spans"]} for e in chosen
    ]


def problems(original: dict, text: str) -> list[str]:
    """Reasons a reworded text cannot be used. An empty list means it passed."""
    found = []
    if not text.strip():
        return ["empty text"]
    if text.strip() == original["text"].strip():
        found.append("not reworded")
    for value, label in original["spans"]:
        if count_word(value, text) == 0:
            found.append(f"{label} {value!r} missing or changed")
    for detail in NEW_DETAIL.findall(text):
        if detail not in original["text"]:
            found.append(f"new detail {detail!r} added")
    if "{" in text or "}" in text:
        found.append("contains a placeholder")
    return found


def check(
    reworded: list[dict], source: list[dict]
) -> tuple[list[dict], list[tuple[str, list[str]]]]:
    """Return the usable reworded examples and the rejected ones with reasons."""
    originals = {e["id"]: e for e in source}
    kept, rejected = [], []
    versions: Counter[str] = Counter()
    for item in reworded:
        source_id = item.get("source_id")
        if source_id not in originals:
            rejected.append((str(source_id), ["unknown source_id"]))
            continue
        original = originals[source_id]
        reasons = problems(original, item.get("text", ""))
        if reasons:
            rejected.append((source_id, reasons))
            continue
        versions[source_id] += 1
        kept.append(
            {
                **original,
                "id": f"{source_id}-r{versions[source_id]}",
                "text": item["text"].strip(),
                "source_id": source_id,
                "reworded": True,
            }
        )
    return kept, rejected


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("sample", help="choose examples to reword")
    p.add_argument("source", type=Path, help="generated .jsonl file")
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, required=True)

    c = commands.add_parser("check", help="check reworded examples")
    c.add_argument("reworded", type=Path, help=".jsonl file with source_id and text")
    c.add_argument("--source", type=Path, required=True, help="the original generated file")
    c.add_argument("--out", type=Path, help="write the originals plus the kept examples here")

    args = parser.parse_args(argv)

    if args.command == "sample":
        chosen = sample(read_jsonl(args.source), args.count, args.seed)
        write_jsonl(chosen, args.out)
        langs = Counter(e["lang"] for e in chosen)
        print(f"Wrote {len(chosen)} examples to {args.out}")
        print("Languages:", ", ".join(f"{k} {v}" for k, v in sorted(langs.items())))
        return

    source = read_jsonl(args.source)
    kept, rejected = check(read_jsonl(args.reworded), source)
    print(f"Kept {len(kept)} of {len(kept) + len(rejected)} reworded examples")
    for source_id, reasons in rejected:
        print(f"  Rejected {source_id}: {'; '.join(reasons)}")
    if args.out:
        write_jsonl(source + kept, args.out)
        print(f"Wrote {len(source) + len(kept)} examples to {args.out}")


if __name__ == "__main__":
    main()
