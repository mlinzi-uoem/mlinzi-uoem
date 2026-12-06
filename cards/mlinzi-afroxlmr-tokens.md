---
license: apache-2.0
language:
- en
- sw
library_name: transformers
pipeline_tag: token-classification
base_model: Davlan/afro-xlmr-base
datasets:
- mlinzi-uoem/mlinzi-data
tags:
- privacy
- pii
- kiswahili
---

# MLINZI-UoEm word-level details model (AfroXLMR-base)

This model marks personal details in English, Kiswahili and mixed English and Kiswahili text written at a university, so they can be hidden before the text is shared with an external AI tool. It is one of the two models used by [MLINZI-UoEm](https://github.com/mlinzi-uoem/mlinzi-uoem), a research prototype that decides whether to allow, redact or block such a text. The other is [mlinzi-afroxlmr-document](https://huggingface.co/mlinzi-uoem/mlinzi-afroxlmr-document).

## Which version to use

This repository holds five training runs, one per seed. The model used by MLINZI-UoEm is seed 46, on the `seed-46` branch at commit `ff12898a6d7209acaafb8488f99307300caea7df`. The `main` branch holds seed 42. Load the chosen model by commit, so later uploads cannot change it:

```python
from transformers import pipeline

detector = pipeline(
    "token-classification",
    model="mlinzi-uoem/mlinzi-afroxlmr-tokens",
    revision="ff12898a6d7209acaafb8488f99307300caea7df",
    aggregation_strategy="simple",
)
detector("Andika barua kwa Grace Achieng, nambari ya usajili STU-0457.")
```

In MLINZI-UoEm, the model's output is combined with regular expressions and written decision rules ([decision-rules.md](https://github.com/mlinzi-uoem/mlinzi-uoem/blob/main/docs/decision-rules.md)); used alone, it does not make the tool's decisions.

## What it marks

Seven kinds of detail, as defined in the [labeling guide](https://github.com/mlinzi-uoem/mlinzi-uoem/blob/main/docs/labeling-guide.md): `STUDENT_NAME`, `STAFF_NAME`, `STUDENT_ID`, `PHONE`, `EMAIL`, `NATIONAL_ID` and `GRADE` (a score tied to an identifiable student). Labels use the B-/I-/O scheme. Titles such as "Dr" or "Bi." are not part of a name. Other details, such as staff payroll numbers, are not covered.

## Training

- Base model: [Davlan/afro-xlmr-base](https://huggingface.co/Davlan/afro-xlmr-base) (MIT license), XLM-R-base further trained on African languages including Kiswahili.
- Data: the 940 training examples of [mlinzi-uoem/mlinzi-data](https://huggingface.co/datasets/mlinzi-uoem/mlinzi-data) `v1.0` (commit `f35d26b`): 426 English, 374 Kiswahili and 140 mixed. All examples are synthetic, generated from templates; none come from real records.
- Settings: 5 epochs, learning rate 3e-5, batch size 16, at most 256 tokens, mixed precision on a Tesla T4, seed 46, with `notebooks/02-train-v1.ipynb` at commit `af3bd5f`.
- Choice: AfroXLMR-base and XLM-R-base were each trained with five seeds, and this run was chosen from validation results before any test set was used ([model-choice.md](https://github.com/mlinzi-uoem/mlinzi-uoem/blob/main/docs/model-choice.md)).

## Evaluation

Scores of this model on its own, from its raw predictions. A detail counts as found only if its first token, last token and kind are all right. Token-level scores give credit for each tokenizer token, including pieces of words.

| Data | Detail precision | Detail recall | Detail F1 | Token-level F1 |
|---|---|---|---|---|
| v1.0 validation (126 generated examples) | 0.977 | 0.984 | 0.980 | 0.994 |
| v1.0 test (134 generated examples) | 0.843 | 0.974 | 0.904 | 0.963 |
| Hand-written test (120 messages written by a person) | 0.750 | 0.841 | 0.793 | 0.907 |

The validation scores were used to choose this run, so they are optimistic. The test sets were used once. Across the five AfroXLMR-base runs, the mean detail F1 on the hand-written test set was 0.758; XLM-R-base's five runs averaged 0.827 there. Results of the whole tool, the comparison with Microsoft Presidio and a review of the mistakes are in [results/README.md](https://github.com/mlinzi-uoem/mlinzi-uoem/blob/main/results/README.md).

## Limitations

- Trained only on synthetic text from templates about a Kenyan university. Real messages are more varied; on the hand-written test set, detail F1 fell from 0.904 to 0.793.
- The hand-written test set has 120 messages by one writer, so its results are uncertain.
- It covers only the seven kinds of detail above. Names of other people in a message, such as a job candidate, may be missed or given the wrong kind.
- Training and the scores reported here used at most 256 tokens of each text. MLINZI-UoEm blocks any text longer than 256 tokens instead of judging part of it. The pipeline example above does not apply that limit, so check the length yourself if you use the model on its own.
- Names from communities and spellings that the templates did not include may be found less reliably. This was not measured.
- It is a research prototype. It has not been tested on real university records and should not be relied on to protect real data without further testing and human review.

## License

Apache License 2.0.

The base model, [AfroXLMR-base](https://huggingface.co/Davlan/afro-xlmr-base), by Jesujoba O. Alabi, David Ifeoluwa Adelani, Marius Mosbach and Dietrich Klakow, is released under the MIT license of its project, [afro-maft](https://github.com/uds-lsv/afro-maft):

> Copyright (c) 2022 Saarland University Spoken Language Systems Group
>
> Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

## Citation

If you use this model, please cite the MLINZI-UoEm repository (see its `CITATION.cff`) and the base model:

```bibtex
@inproceedings{alabi-etal-2022-adapting,
  title = {Adapting Pre-trained Language Models to {A}frican Languages via Multilingual Adaptive Fine-Tuning},
  author = {Alabi, Jesujoba O. and Adelani, David Ifeoluwa and Mosbach, Marius and Klakow, Dietrich},
  booktitle = {Proceedings of the 29th International Conference on Computational Linguistics},
  pages = {4336--4349},
  year = {2022},
  address = {Gyeongju, Republic of Korea}
}
```
