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
text = "Draft an email to {STUDENT_NAME}, admission number {STUDENT_ID}, telling them that their CAT score for {COURSE} is {GRADE} out of {MAX_MARKS}."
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
| `{STUDENT_ID}` | A fictional admission number, such as `STU-0457` |
| `{PHONE}` | A fictional phone number |
| `{EMAIL}` | A fictional email address on an `example` domain |
| `{NATIONAL_ID}` | A fictional national ID number |
| `{GRADE}` | A score from 0 to `{MAX_MARKS}`, or from 0 to 100 if the template has no `{MAX_MARKS}` |

Other placeholders add variety and are not recorded as spans:

| Placeholder | Filled with |
|---|---|
| `{COURSE}` | A course code, such as `COSC 210` |
| `{MAX_MARKS}` | The maximum score, such as `30` or `100` |
| `{TITLE}` | A title in the template's language, such as `Dr` or `Bw.` |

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
