"""Generate synthetic, automatically labeled examples from templates.

Templates live in ``data/templates/`` (see the README there). The generator fills
each placeholder with a fictional value and, because it inserts the values itself,
records exactly which words are sensitive. Every example is written in the format
described in ``docs/labeling-guide.md``.

Run it from the repository root, for example::

    python -m mlinzi.generate --count 600 --seed 42 --out data/generated/v0.1.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import re
import tomllib
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
TEMPLATES_DIR = DATA_DIR / "templates"

LANGUAGES = ("en", "sw", "mixed")
DOC_LABELS = ("NONE", "EXAM_CONTENT", "CONFIDENTIAL_INTERNAL")

#: Placeholders whose values are sensitive and recorded as spans.
SENSITIVE = (
    "STUDENT_NAME",
    "STAFF_NAME",
    "STUDENT_ID",
    "PHONE",
    "EMAIL",
    "NATIONAL_ID",
    "GRADE",
)
#: Placeholders that only add variety.
FILLERS = ("COURSE", "MAX_MARKS", "TITLE")
#: Placeholders filled with a person's name.
PEOPLE = ("STUDENT_NAME", "STAFF_NAME")

#: Target shares from the labeling guide.
LANGUAGE_SHARE = {"en": 0.45, "sw": 0.40, "mixed": 0.15}
DECISION_SHARE = {"Allow": 0.35, "Redact": 0.40, "Block": 0.25}

PLACEHOLDER = re.compile(r"\{([A-Z_]+?)(?:_(\d+))?\}")
#: A maximum written right after a grade, as in "{GRADE} out of 30" or "{GRADE} kati ya 30".
FIXED_MAX = re.compile(r"\{GRADE(?:_\d+)?\}\s*(?:out of|kati ya|/)\s*(\d+)")
MAX_ATTEMPTS = 20
# After a miss, a language and decision gets a deeper search of this many tries
# per template before it is set aside for the rest of the run.
DEEP_SEARCH = 2000


@dataclass(frozen=True)
class Template:
    id: str
    lang: str
    doc_label: str
    text: str

    @property
    def placeholders(self) -> list[tuple[str, str]]:
        """(name, key) pairs in order; the key tells repeated people apart."""
        return [
            (m.group(1), m.group(1) + (f"_{m.group(2)}" if m.group(2) else ""))
            for m in PLACEHOLDER.finditer(self.text)
        ]

    @property
    def decision(self) -> str:
        return decide(self.doc_label, any(n in SENSITIVE for n, _ in self.placeholders))


def decide(doc_label: str, has_spans: bool) -> str:
    """Apply the decision rules in ``docs/decision-rules.md`` (rules 2 to 4)."""
    if doc_label in ("EXAM_CONTENT", "CONFIDENTIAL_INTERNAL"):
        return "Block"
    if has_spans:
        return "Redact"
    return "Allow"


def load_templates(directory: Path = TEMPLATES_DIR) -> list[Template]:
    """Load and check all templates, one file per language."""
    templates = []
    seen = set()
    for lang in LANGUAGES:
        path = directory / f"{lang}.toml"
        if not path.exists():
            continue
        with path.open("rb") as f:
            entries = tomllib.load(f).get("templates", [])
        for entry in entries:
            t = Template(entry["id"], lang, entry["doc_label"], entry["text"])
            if t.id in seen:
                raise ValueError(f"Duplicate template id: {t.id}")
            if t.doc_label not in DOC_LABELS:
                raise ValueError(f"{t.id}: unknown doc_label {t.doc_label!r}")
            for name, _ in t.placeholders:
                if name not in SENSITIVE + FILLERS:
                    raise ValueError(f"{t.id}: unknown placeholder {{{name}}}")
            seen.add(t.id)
            templates.append(t)
    return templates


def load_values(directory: Path = TEMPLATES_DIR) -> dict:
    with (directory / "values.toml").open("rb") as f:
        return tomllib.load(f)


class Filler:
    """Makes fictional values, keeping one value per placeholder key."""

    def __init__(
        self, values: dict, rng: random.Random, lang: str, has_max: bool, fixed_max: int | None
    ) -> None:
        self.values = values
        self.rng = rng
        self.lang = lang
        self.has_max = has_max
        self.fixed_max = fixed_max
        self.chosen: dict[str, str] = {}
        self.gender: dict[str, str] = {}

    def value(self, name: str, key: str) -> str:
        if key not in self.chosen:
            used = set(self.chosen.values())
            for _ in range(MAX_ATTEMPTS):
                gender, candidate = self._person() if name in PEOPLE else (None, self._make(name))
                if candidate not in used:
                    break
            self.chosen[key] = candidate
            if gender is not None:
                self.gender[key] = gender
        return self.chosen[key]

    def title(self, person_name: str | None, person_key: str | None) -> str:
        """A title that suits the person it comes before, such as Ms for a woman."""
        titles = self.values["titles"][self.lang]
        gender = "any"
        if person_key is not None:
            self.value(person_name, person_key)
            gender = self.gender[person_key]
        if gender != "any" and self.rng.random() < 0.5:
            return self.rng.choice(titles[gender])
        return self.rng.choice(titles["any"])

    def _person(self) -> tuple[str, str]:
        """A fictional full name and the gender its first name is used for."""
        r, v = self.rng, self.values
        groups = {
            "female": v["first_names_female"],
            "male": v["first_names_male"],
            "any": v["first_names_any"],
        }
        gender = r.choices(list(groups), weights=[len(g) for g in groups.values()])[0]
        surnames = v["last_names"] + (v["last_names_female"] if gender == "female" else [])
        return gender, f"{r.choice(groups[gender])} {r.choice(surnames)}"

    def _make(self, name: str) -> str:
        r, v = self.rng, self.values
        match name:
            case "STUDENT_ID":
                # Mostly the University of Embu style: programme/serial/year.
                if r.random() < 0.9:
                    programme = r.choice(v["programme_codes"])
                    return f"{programme}/{r.randint(10000, 99999)}/{r.randint(2019, 2026)}"
                return f"STU-{r.randint(1, 9999):04d}"
            case "PHONE":
                prefix = r.choice(v["mobile_prefixes"])
                rest = "".join(str(r.randint(0, 9)) for _ in range(10 - len(prefix)))
                number = prefix + rest  # 10 digits, starting with 0
                return r.choice(
                    [
                        f"{number[:4]} {number[4:7]} {number[7:]}",
                        number,
                        f"+254 {number[1:4]} {number[4:7]} {number[7:]}",
                        f"254{number[1:]}",
                    ]
                )
            case "EMAIL":
                student_id = self.chosen.get("STUDENT_ID", "")
                if student_id.count("/") == 2 and r.random() < 0.5:
                    # Student addresses use the middle part of the registration number.
                    return f"{student_id.split('/')[1]}@{v['student_email_domain']}"
                person = self.chosen.get("STUDENT_NAME") or self.chosen.get("STAFF_NAME")
                if person is None:
                    person = self._person()[1]
                first, last = person.lower().split(" ", 1)
                local = r.choice([f"{first}.{last}", f"{first[0]}.{last}", f"{first}{last[0]}"])
                return f"{local}@{r.choice(v['email_domains'])}"
            case "NATIONAL_ID":
                # Second-generation ID numbers have 8 digits; the Maisha Namba
                # issued to newly registered people has 9.
                if r.random() < 0.7:
                    return str(r.randint(10_000_000, 49_999_999))
                return str(r.randint(100_000_000, 999_999_999))
            case "GRADE":
                if self.fixed_max is not None:
                    top = self.fixed_max
                elif self.has_max:
                    top = int(self.value("MAX_MARKS", "MAX_MARKS"))
                else:
                    top = 100
                return str(r.randint(0, top))
            case "MAX_MARKS":
                return str(r.choice(v["max_marks"]))
            case "COURSE":
                code = r.choice(v["course_codes"])
                # Usually written "CSC 211"; sometimes without the space.
                return code.replace(" ", "") if r.random() < 0.2 else code
        raise ValueError(f"Unknown placeholder {{{name}}}")


def count_word(value: str, text: str) -> int:
    """Count whole-word occurrences, so "18" is not found inside "STU-0187"."""
    return len(re.findall(rf"(?<!\w){re.escape(value)}(?!\w)", text))


def fill(template: Template, values: dict, rng: random.Random) -> dict | None:
    """Fill one template. Returns None if a sensitive value would be ambiguous."""
    has_max = any(name == "MAX_MARKS" for name, _ in template.placeholders)
    fixed = FIXED_MAX.search(template.text)
    filler = Filler(values, rng, template.lang, has_max, int(fixed.group(1)) if fixed else None)
    # Fill MAX_MARKS first so a grade never exceeds it.
    if has_max:
        filler.value("MAX_MARKS", "MAX_MARKS")

    inserted: Counter[str] = Counter()
    spans: list[list[str]] = []
    parts, last = [], 0
    found = list(PLACEHOLDER.finditer(template.text))
    for i, m in enumerate(found):
        name = m.group(1)
        key = name + (f"_{m.group(2)}" if m.group(2) else "")
        if name == "TITLE":
            # A title belongs to the next person in the text.
            person = next((n for n in found[i + 1 :] if n.group(1) in PEOPLE), None)
            person_name = person.group(1) if person else None
            person_key = (
                person.group(1) + (f"_{person.group(2)}" if person.group(2) else "")
                if person
                else None
            )
            value = filler.title(person_name, person_key)
        else:
            value = filler.value(name, key)
        parts += [template.text[last : m.start()], value]
        last = m.end()
        if name in SENSITIVE:
            inserted[value] += 1
            if [value, name] not in spans:
                spans.append([value, name])
    parts.append(template.text[last:])
    text = "".join(parts)

    # Each sensitive value must appear exactly where it was inserted and nowhere else.
    if any(count_word(value, text) != n for value, n in inserted.items()):
        return None

    return {
        "lang": template.lang,
        "text": text,
        "spans": spans,
        "doc_label": template.doc_label,
        "decision": decide(template.doc_label, bool(spans)),
        "template_id": template.id,
    }


def check_spans(example: dict) -> bool:
    """True if every span still appears in the text as a whole word.

    Use this after an example is reworded, to drop examples whose sensitive
    words were changed or removed.
    """
    return all(count_word(value, example["text"]) > 0 for value, _ in example["spans"])


def _new_example(
    pool: list[Template],
    values: dict,
    rng: random.Random,
    seen_texts: set[str],
    tries: int = MAX_ATTEMPTS,
) -> dict | None:
    """Fill templates from one language and decision until the text is new.

    Retrying within the same language and decision keeps the shares on target.
    Picking a new language and decision after a duplicate would favor kinds
    whose templates rarely repeat, such as Redact.

    Templates are tried in shuffled rounds, so every template gets a turn
    before giving up. A template without placeholders can only make one text,
    so it is removed from ``pool`` once that text is taken.
    """
    order: list[Template] = []
    for _ in range(max(tries, len(pool))):
        if not pool:
            return None
        if not order:
            order = rng.sample(pool, len(pool))
        template = order.pop()
        example = fill(template, values, rng)
        if not template.placeholders:
            pool.remove(template)
        if example is not None and example["text"] not in seen_texts:
            return example
    return None


def generate(
    count: int,
    seed: int = 0,
    templates: list[Template] | None = None,
    values: dict | None = None,
) -> list[dict]:
    """Generate ``count`` examples, aiming for the language and decision balance
    in the labeling guide among the templates available."""
    templates = templates if templates is not None else load_templates()
    values = values if values is not None else load_values()
    if not templates:
        raise ValueError("No templates found")

    by_cell: dict[tuple[str, str], list[Template]] = {}
    for t in templates:
        by_cell.setdefault((t.lang, t.decision), []).append(t)

    pools = {cell: list(ts) for cell, ts in by_cell.items()}
    rng = random.Random(seed)
    examples, seen_texts = [], set()
    # Kinds whose deep search found no new text. Random search cannot prove
    # that no new text is left, but after DEEP_SEARCH tries per template any
    # text that is left is very unlikely to be found.
    set_aside: set[tuple[str, str]] = set()
    shares = {
        lang_dec: LANGUAGE_SHARE[lang_dec[0]] * DECISION_SHARE[lang_dec[1]] for lang_dec in pools
    }
    total = sum(shares.values())
    made: Counter[tuple[str, str]] = Counter()
    while len(examples) < count:
        cells = [cell for cell, pool in pools.items() if pool and cell not in set_aside]
        if not cells:
            if not any(pools.values()):
                reason = "every template has been used"
            else:
                reason = (
                    f"no new text was found after {DEEP_SEARCH} tries per template, "
                    "though a few may be left"
                )
            raise RuntimeError(
                f"Only {len(examples)} unique examples could be made: {reason}. "
                "Add more templates or ask for fewer examples."
            )
        # Fill the language and decision furthest below its target count, so
        # every language keeps the decision mix instead of drifting by chance.
        target = len(examples) + 1
        cell = max(cells, key=lambda c: (shares[c] / total * target - made[c], rng.random()))
        pool = pools[cell]
        example = _new_example(pool, values, rng, seen_texts)
        if example is None:
            # A quick miss happens often near the end; search deeper right away
            # so this kind keeps its share while the others are still producing.
            example = _new_example(pool, values, rng, seen_texts, DEEP_SEARCH * len(pool))
        if example is None:
            set_aside.add(cell)
            continue
        seen_texts.add(example["text"])
        made[cell] += 1
        # Ids follow generation order, so a larger run with the same seed keeps
        # every id of a smaller run on the same text. Training shuffles the data.
        examples.append({"id": f"gen-{len(examples) + 1:05d}", **example})
    return examples


def decisions_below_target(examples: list[dict], tolerance: float = 0.05) -> dict[str, float]:
    """Decisions whose share is more than ``tolerance`` below the target.

    This happens when there are too few templates of a kind to make enough
    different examples.
    """
    counts = Counter(e["decision"] for e in examples)
    shares = {d: counts[d] / len(examples) for d in DECISION_SHARE}
    # Rounding stops float error from flagging a share exactly at the cutoff.
    return {d: s for d, s in shares.items() if round(DECISION_SHARE[d] - s, 9) > tolerance}


def languages_short_of(examples: list[dict], decision: str, tolerance: float = 0.05) -> list[str]:
    """Languages in which ``decision`` is more than ``tolerance`` below its target.

    Each language keeps the same decision mix, so the language of a text does
    not hint at the decision.
    """
    short = []
    for lang in LANGUAGE_SHARE:
        in_lang = [e for e in examples if e["lang"] == lang]
        if not in_lang:
            continue
        share = sum(e["decision"] == decision for e in in_lang) / len(in_lang)
        if round(DECISION_SHARE[decision] - share, 9) > tolerance:
            short.append(lang)
    return short


def balance_warnings(examples: list[dict], tolerance: float = 0.05) -> list[str]:
    """Describe every decision share more than ``tolerance`` below its target,
    overall and within each language, checked separately."""
    lines = [
        f"Warning: {name} is {share:.1%} of all examples (target {DECISION_SHARE[name]:.0%})."
        for name, share in decisions_below_target(examples, tolerance).items()
    ]
    for name in DECISION_SHARE:
        for lang in languages_short_of(examples, name, tolerance):
            in_lang = [e for e in examples if e["lang"] == lang]
            share = sum(e["decision"] == name for e in in_lang) / len(in_lang)
            lines.append(
                f"Warning: {name} is {share:.1%} of {lang} examples "
                f"(target {DECISION_SHARE[name]:.0%})."
            )
    return lines


def write_jsonl(examples: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for example in examples:
            f.write(json.dumps(example, ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--count", type=int, required=True, help="number of examples")
    parser.add_argument("--seed", type=int, default=0, help="random seed")
    parser.add_argument("--out", type=Path, required=True, help="output .jsonl file")
    args = parser.parse_args(argv)

    examples = generate(args.count, seed=args.seed)
    write_jsonl(examples, args.out)

    langs = Counter(e["lang"] for e in examples)
    decisions = Counter(e["decision"] for e in examples)
    print(f"Wrote {len(examples)} examples to {args.out}")
    print("Languages:", ", ".join(f"{k} {v}" for k, v in sorted(langs.items())))
    print("Decisions:", ", ".join(f"{k} {v}" for k, v in sorted(decisions.items())))
    for line in balance_warnings(examples):
        print(line)


if __name__ == "__main__":
    main()
