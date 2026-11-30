# Templates

Templates are sentence patterns used to generate the synthetic dataset. Each template has blanks, called placeholders, that the generator fills with fictional details. Because the generator inserts the details itself, it records exactly where each sensitive detail is, so generated examples need no manual labeling.

There is one file per language:

- `en.toml`: English
- `sw.toml`: Kiswahili
- `mixed.toml`: English and Kiswahili mixed in one text

The fictional names, course codes and other values used to fill the placeholders are in `values.toml`.

## Writing a template

Each template is a `[[templates]]` entry:

```toml
[[templates]]
id = "en-marks-01"
doc_label = "NONE"
text = "Draft an email to {STUDENT_NAME}, admission number {STUDENT_ID}, telling them that their CAT score for {COURSE} is {GRADE} out of 30."
```

- `id`: unique name. Start with the file's language (`en`, `sw` or `mixed`), then a short topic and a number.
- `doc_label`: the whole-text label from the [labeling guide](../../docs/labeling-guide.md): `NONE`, `EXAM_CONTENT` or `CONFIDENTIAL_INTERNAL`.
- `text`: the sentence, with placeholders in curly braces. If the text contains a double quote, write it as `\"`.

The generator works out the decision (Allow, Redact or Block) from the placeholders and `doc_label`, using the [decision rules](../../docs/decision-rules.md).

## Placeholders

Sensitive placeholders are recorded as spans. Their names match the word-level labels:

| Placeholder | Filled with |
|---|---|
| `{STUDENT_NAME}` | A fictional student name |
| `{STAFF_NAME}` | A fictional staff name, without a title |
| `{STUDENT_ID}` | A fictional admission number, mostly in the University of Embu style such as `B141/12345/2024`, sometimes like `STU-0457` |
| `{PHONE}` | A fictional Kenyan mobile number starting with 07 or 01, in several common formats |
| `{EMAIL}` | A fictional email address on an `example` domain |
| `{NATIONAL_ID}` | A fictional national ID number: 8 digits, or 9 digits like the newer Maisha Namba |
| `{GRADE}` | A score no higher than the maximum: the number written after it ("out of 30", "kati ya 30"), or `{MAX_MARKS}`, or 100 |

Other placeholders add variety and are not recorded as spans:

| Placeholder | Filled with |
|---|---|
| `{COURSE}` | A University of Embu unit code, such as `CSC 211` |
| `{MAX_MARKS}` | The maximum score, such as `30`, `70` or `100` |
| `{TITLE}` | A title in the template's language that suits the next person in the text: `Ms` or `Bi.` for a woman, `Mr` or `Bw.` for a man, or `Dr`, `Prof.` or `Dkt.` for anyone |

Write the maximum directly when the context fixes it, for example "CAT score ... {GRADE} out of 30", since CATs are usually out of 30. Use `{MAX_MARKS}` only when any maximum would make sense.

`{COURSE}` picks a unit from any subject. If the text is about a specific subject, such as a question on operating systems, write a matching unit code directly instead, for example `CSC 223 Operating Systems`.

To refer to two different people of the same kind, add a number: `{STUDENT_NAME}` and `{STUDENT_NAME_2}` are different students. Using the same placeholder twice refers to the same person.

## What makes a good template

- It reads like something a real student, lecturer or staff member would type into an AI tool.
- It covers all three decisions:
  - **Allow:** no sensitive placeholders and `doc_label = "NONE"`, for example a general teaching request.
  - **Redact:** at least one sensitive placeholder and `doc_label = "NONE"`.
  - **Block:** `doc_label` of `EXAM_CONTENT` or `CONFIDENTIAL_INTERNAL`.
- It includes hard cases: texts that look sensitive but are not (a class average, a released past paper, a public figure), and texts with a single detail hidden in a long paragraph.
- Every template is reviewed by another team member before it is merged.
- It never contains real names, numbers or documents.

## Generating examples

From the repository root:

```bash
python -m mlinzi.generate --count 600 --seed 42 --out data/generated/v0.1.jsonl
```

The same seed always produces the same examples. Generated files are not committed; dataset versions are uploaded to the Hugging Face Hub. Each example also records the `template_id` it came from, so examples from the same template can be kept in the same split.

## Rewording examples

To make examples sound less like templates, some of them are reworded by a person or an AI tool, and then checked:

```bash
python -m mlinzi.reword sample data/generated/v0.1.jsonl --count 150 --out data/generated/to-reword.jsonl
python -m mlinzi.reword check data/generated/reworded.jsonl --source data/generated/v0.1.jsonl --out data/generated/v0.1-final.jsonl
```

`to-reword.jsonl` lists each chosen example with the values that must be kept (`keep`). The reworded file needs one JSON object per line with `source_id` (the original `id`) and the new `text`; labels are copied from the original. An example is kept only if every sensitive value is still there exactly as written, no new long numbers or email addresses were added, and the text actually changed. The tool and model used for rewording are recorded in the dataset card.

## Splitting into training, validation and test sets

```bash
python -m mlinzi.split data/generated/v1.0.jsonl --out-dir data/generated/v1.0
```

This writes `train.jsonl`, `validation.jsonl` and `test.jsonl` (about 80%, 10% and 10%). All examples from the same template, including reworded ones, go to the same set, so a model cannot do well on the test set by remembering near-identical training examples. Templates are shared out separately for each language and decision, so every set keeps a similar mix.
