# Labeling guide

This guide explains how examples in the MLINZI-UoEm dataset are labeled.

Each example has two kinds of labels:

1. **Word-level labels** mark the exact words that must be hidden.
2. **A whole-text label** describes the text as a whole.

The decision (Allow, Redact or Block) is then derived from these labels using the rules in [decision-rules.md](decision-rules.md).

## Word-level labels

| Label | What it covers | Example |
|---|---|---|
| `STUDENT_NAME` | Name of a student | "Grace Achieng" |
| `STAFF_NAME` | Name of a staff member, when the text is about that person | "Dr Kamau" in a disciplinary note |
| `STUDENT_ID` | Admission or registration numbers | "B141/12345/2024" or "STU-0457" |
| `PHONE` | Phone numbers | "0712 345 678" |
| `EMAIL` | Email addresses | "g.achieng@example.ac.ke" |
| `NATIONAL_ID` | National ID or passport numbers | "ID 12345678" |
| `GRADE` | The score itself, **only** when tied to an identifiable student | "18" in "18 out of 30" next to a student's name |

### Rules for marking spans

- Mark the smallest span that contains the sensitive detail.
- For grades, mark only the score, not the maximum: in "18 out of 30" or "18 kati ya 30", mark "18".
- Titles stay **outside** the name span: "Dr", "Prof.", "Mr", "Ms", "Bw." and "Bi." are not part of the name.
- Do not label a grade that cannot be linked to a person, for example "the class average was 62".
- Names of public figures, authors and places are not sensitive and are not labeled.
- The same rules apply in English, Kiswahili and mixed text.

## Whole-text labels

| Label | What it covers |
|---|---|
| `EXAM_CONTENT` | An unreleased examination paper, marking scheme or answer key, or questions clearly taken from one |
| `CONFIDENTIAL_INTERNAL` | Draft policies, disciplinary matters, unpublished research data and similar internal documents |
| `NONE` | Everything else |

### The examination boundary

- **Block:** a full or partial unreleased paper, marking scheme or answer key; a lecturer pasting their own draft paper for an exam that has not been sat.
- **Allow:** general teaching requests such as "suggest five questions on photosynthesis", and released past papers ("hard negatives").

The dataset includes examples on both sides of this boundary so the model learns where the line is.

## Example format

Examples are stored as JSON Lines, one example per line:

```json
{"id": "sw-redact-01", "lang": "sw", "text": "Andika barua pepe kwa Bw. Kevin Mutua, nambari ya usajili STU-0312, kumjulisha kuwa alama yake ya CAT ni 18 kati ya 30.", "spans": [["Kevin Mutua", "STUDENT_NAME"], ["STU-0312", "STUDENT_ID"], ["18", "GRADE"]], "doc_label": "NONE", "decision": "Redact"}
```

- `lang` is `en`, `sw` or `mixed`.
- `spans` lists the exact text of each sensitive detail and its label. Scripts convert these to character offsets and word-level tags for training.
- `decision` is derived from the labels and checked by a reviewer.

## Dataset balance

The dataset aims for the following balance:

- Language: about 45% English, 40% Kiswahili and 15% mixed English and Kiswahili.
- Decision: about 35% Allow, 40% Redact and 25% Block.
- The same decision mix within each language, so the language of a text does not hint at the decision. If one language cannot reach its share of a decision, the generator warns and names that language; the fix is more templates in that language, not examples taken from another language.
- Names drawn from many Kenyan communities, plus some international students.
- "Hard negatives" (texts that look sensitive but are not) and "hard positives" (for example, a single admission number in a long paragraph).
