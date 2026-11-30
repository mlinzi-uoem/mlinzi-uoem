from collections import Counter

from mlinzi.generate import generate
from mlinzi.split import SPLITS, split


def test_split_keeps_templates_together_and_covers_everything():
    examples = generate(1200, seed=42)
    splits = split(examples, seed=42)
    assert sum(len(rows) for rows in splits.values()) == len(examples)

    templates = {name: {e["template_id"] for e in rows} for name, rows in splits.items()}
    for a in SPLITS:
        for b in SPLITS:
            if a != b:
                assert not templates[a] & templates[b]


def test_split_sizes_and_mix_are_close_to_target():
    examples = generate(1200, seed=42)
    splits = split(examples, seed=42)
    for name in ("validation", "test"):
        assert 0.07 <= len(splits[name]) / len(examples) <= 0.16
        decisions = Counter(e["decision"] for e in splits[name])
        assert set(decisions) == {"Allow", "Redact", "Block"}
        langs = Counter(e["lang"] for e in splits[name])
        assert set(langs) == {"en", "sw", "mixed"}


def test_split_is_reproducible():
    examples = generate(300, seed=1)
    assert split(examples, seed=3) == split(examples, seed=3)
