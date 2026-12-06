---
license: apache-2.0
language:
- en
- sw
library_name: transformers
pipeline_tag: text-classification
base_model: FacebookAI/xlm-roberta-base
datasets:
- mlinzi-uoem/mlinzi-data
tags:
- privacy
- kiswahili
---

# MLINZI-UoEm comparison model: XLM-R-base, whole-text label

This model labels a whole English, Kiswahili or mixed English and Kiswahili university text as exam content, a confidential internal document, or neither. It was trained to compare base models for [MLINZI-UoEm](https://github.com/mlinzi-uoem/mlinzi-uoem), a research prototype that decides whether to allow, redact or block such a text before it is shared with an external AI tool. **MLINZI-UoEm does not use this model**; it uses [mlinzi-afroxlmr-document](https://huggingface.co/mlinzi-uoem/mlinzi-afroxlmr-document), trained the same way from AfroXLMR-base.

## Versions

This repository holds five training runs of [FacebookAI/xlm-roberta-base](https://huggingface.co/FacebookAI/xlm-roberta-base) (MIT license), with seeds 42 to 46: seed 42 on the `main` branch and the others on the branches `seed-43` to `seed-46`. Each run's commit is recorded in `results/v1.0/` in the repository; load a run by its commit.

All runs were trained like the chosen model, on the 940 synthetic training examples of [mlinzi-uoem/mlinzi-data](https://huggingface.co/datasets/mlinzi-uoem/mlinzi-data) `v1.0`, with the settings in [mlinzi-afroxlmr-document](https://huggingface.co/mlinzi-uoem/mlinzi-afroxlmr-document). Labels are defined in the [labeling guide](https://github.com/mlinzi-uoem/mlinzi-uoem/blob/main/docs/labeling-guide.md).

## Evaluation

Mean ± sample standard deviation of macro F1 across the five runs, on their raw predictions:

| v1.0 test (134 generated examples) | Hand-written test (120 messages written by a person) |
|---|---|
| 0.845 ± 0.084 | 0.762 ± 0.084 |

How these compare with AfroXLMR-base, and why AfroXLMR-base was chosen before testing, are in [results/README.md](https://github.com/mlinzi-uoem/mlinzi-uoem/blob/main/results/README.md) and [model-choice.md](https://github.com/mlinzi-uoem/mlinzi-uoem/blob/main/docs/model-choice.md).

## Limitations

The limitations of [mlinzi-afroxlmr-document](https://huggingface.co/mlinzi-uoem/mlinzi-afroxlmr-document) apply here too: synthetic training data, a small hand-written test set, training and scoring on at most 256 tokens of each text, and no testing on real university records. It is a research prototype and should not be relied on to protect real data.

## License

Apache License 2.0.

The base model, [XLM-R-base](https://huggingface.co/FacebookAI/xlm-roberta-base), by Facebook AI (Conneau et al., 2020), was first released in [fairseq](https://github.com/facebookresearch/fairseq) under its MIT license:

> Copyright (c) Facebook, Inc. and its affiliates.
>
> Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
