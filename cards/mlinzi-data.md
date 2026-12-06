---
license: cc-by-4.0
language:
- en
- sw
pretty_name: MLINZI-UoEm synthetic university texts
task_categories:
- token-classification
- text-classification
size_categories:
- 1K<n<10K
tags:
- privacy
- pii
- kiswahili
- synthetic
configs:
- config_name: default
  data_files:
  - split: train
    path: v1.0/train.jsonl
  - split: validation
    path: v1.0/validation.jsonl
  - split: test
    path: v1.0/test.jsonl
---

# MLINZI-UoEm synthetic university texts

1,200 synthetic texts of the kind university students and staff might paste into an external AI tool, in English, Kiswahili and mixed English and Kiswahili. Each text is labeled with the personal details it contains, whether it is exam content or a confidential document, and the resulting decision: Allow, Redact or Block. It was made to train and evaluate [MLINZI-UoEm](https://github.com/mlinzi-uoem/mlinzi-uoem), a research prototype that checks such texts before they are shared.

**Every text is synthetic.** The texts were generated from templates written by the team, with fictional names, numbers and addresses. None comes from real student, staff or institutional records.

## Version

Use the `v1.0` tag (commit `f35d26bfed9328a13abc053a7e2341d9bc802e3a`), which the models and results of MLINZI-UoEm v1.0 were built on:

```python
from datasets import load_dataset

data = load_dataset(
    "mlinzi-uoem/mlinzi-data",
    revision="v1.0",
    data_files={
        "train": "v1.0/train.jsonl",
        "validation": "v1.0/validation.jsonl",
        "test": "v1.0/test.jsonl",
    },
)
```

## Contents

| Split | Texts | English | Kiswahili | Mixed |
|---|---|---|---|---|
| train | 940 | 426 | 374 | 140 |
| validation | 126 | 56 | 50 | 20 |
| test | 134 | 58 | 56 | 20 |
| **total** | **1,200** | **540** | **480** | **180** |

The dataset aims for about 35% Allow, 40% Redact and 25% Block within each language, so that the language of a text does not hint at its decision; the shares reached differ somewhat between languages. The test split has 42 Allow, 49 Redact and 43 Block texts; 20 are exam content and 23 confidential.

Examples made from the same template, including reworded versions, are near-twins, so each template's examples are in one split only ([split.py](https://github.com/mlinzi-uoem/mlinzi-uoem/blob/main/src/mlinzi/split.py)). Validation and test therefore use templates not seen in training.

## Fields

Each line of the JSON Lines files is one example, for instance (the `id` and `template_id` here are illustrative):

```json
{"id": "sw-redact-01", "lang": "sw", "text": "Andika barua pepe kwa Bw. Kevin Mutua, nambari ya usajili STU-0312, kumjulisha kuwa alama yake ya CAT ni 18 kati ya 30.", "spans": [["Kevin Mutua", "STUDENT_NAME"], ["STU-0312", "STUDENT_ID"], ["18", "GRADE"]], "doc_label": "NONE", "decision": "Redact", "template_id": "sw-redact-cat-01"}
```

- `id`: the example's identifier.
- `lang`: `en`, `sw` or `mixed`.
- `text`: the text.
- `spans`: the exact text of each personal detail and its kind: `STUDENT_NAME`, `STAFF_NAME`, `STUDENT_ID`, `PHONE`, `EMAIL`, `NATIONAL_ID` or `GRADE`.
- `doc_label`: `EXAM_CONTENT`, `CONFIDENTIAL_INTERNAL` or `NONE`.
- `decision`: `Allow`, `Redact` or `Block`, derived from the labels by the rules in [decision-rules.md](https://github.com/mlinzi-uoem/mlinzi-uoem/blob/main/docs/decision-rules.md).
- `template_id`: the template the example was generated from.
- `source_id` and `reworded`: only on reworded examples (see below). `source_id` is the `id` of the original example and `reworded` is `true`.

The [labeling guide](https://github.com/mlinzi-uoem/mlinzi-uoem/blob/main/docs/labeling-guide.md) defines every label, including where exam content ends and general teaching requests begin.

## How it was made

1. The team wrote sentence templates in English, Kiswahili and mixed text ([data/templates](https://github.com/mlinzi-uoem/mlinzi-uoem/tree/main/data/templates)), including texts that look sensitive but are not, and single details hidden in longer texts.
2. The generator ([generate.py](https://github.com/mlinzi-uoem/mlinzi-uoem/blob/main/src/mlinzi/generate.py)) filled each template with fictional values and, because it inserted the values itself, recorded the labels exactly.
3. Some examples were reworded, with the help of an AI tool, to sound less like templates. A reworded version kept the original's labels and was used only if it passed automatic checks: every labeled detail still appears unchanged; any email-like text or run of four or more digits must also appear somewhere in the original text; and no template placeholder is left. Other changes, such as a new name or a number changed into part of an existing one, are not caught by these checks and were left to the review ([reword.py](https://github.com/mlinzi-uoem/mlinzi-uoem/blob/main/src/mlinzi/reword.py)).
4. The team reviewed the examples against the labeling guide and fixed the templates that produced problems.

## Uses

- Training and evaluating models that find personal details, exam content and confidential documents in English and Kiswahili university texts.
- Comparing such models with rule-based tools.

It is not suitable for measuring how a tool will perform on real university text: on 120 messages written by a person, MLINZI-UoEm did noticeably worse than on this dataset's test split ([results/README.md](https://github.com/mlinzi-uoem/mlinzi-uoem/blob/main/results/README.md)).

## Limitations and bias

- Template-based text is more regular than real writing. Models trained on it may learn the templates' wording more than the meaning of a request.
- The texts are about one kind of setting, a Kenyan public university, and use its terms (CAT, senate, admission numbers).
- Names were drawn from many Kenyan communities and some international ones, but not from every community or spelling.
- Only seven kinds of personal detail are labeled. Others, such as staff payroll numbers, are not.
- The Kiswahili and mixed texts reflect usage common in Kenya, which may differ from usage elsewhere.

## License

[Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/). Please cite the MLINZI-UoEm repository (see its `CITATION.cff`).
