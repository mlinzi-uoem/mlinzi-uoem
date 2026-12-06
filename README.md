# MLINZI-UoEm

**Detecting sensitive university information before it reaches AI tools.**

MLINZI-UoEm is a research prototype that checks English and Kiswahili text before university staff paste it into an external AI tool such as ChatGPT or Gemini. It finds sensitive details, such as student names, admission numbers and unreleased examination content, and returns one of three decisions:

| Decision | Meaning | Example |
|---|---|---|
| **Allow** | Nothing sensitive found; the text can be sent as it is. | "Explain precision and recall for my second-year students." |
| **Redact** | Personal details are replaced with numbered placeholders. | "Mary Wanjiku, STU-001, scored 72" becomes "[STUDENT NAME 1], [STUDENT ID 1], scored 72" |
| **Block** | The text should not be sent at all. | A draft of an examination that has not yet been sat. |

Each decision comes with a short reason, so the user understands why.

> MLINZI-UoEm is a research prototype developed for the AI Research Foundations for Higher Education Capstone Project Hackathon. It is **not** intended for use with real university information.

*Mlinzi* means "guard" in Kiswahili.

## Why this project

University staff increasingly use external AI tools for teaching, research and administrative work. When they paste in their work, they can share student records or examination materials with a third-party service without meaning to. Existing tools such as Microsoft Presidio detect common personal data, but their default setup is English-only and they are not designed to recognize university content such as unreleased examination questions. This prototype tests whether a small fine-tuned model can cover both gaps.

## Scope

**In scope:** a prototype model and demo that classifies synthetic English, Kiswahili and mixed text as Allow, Redact or Block, with redaction and a short reason.

**Out of scope:** deployment in universities, integration with external AI services or browsers, document or file uploads, a complete institutional gateway, and any real student, staff or institutional records.

## Approach

1. **Data:** 1,200 synthetic examples generated from templates and reviewed by the team, plus a separate test set of 120 messages written by a person. No real personal data is used.
2. **Model:** [AfroXLMR-base](https://huggingface.co/Davlan/afro-xlmr-base), a language model adapted for African languages including Kiswahili, fine-tuned to do two things: mark the sensitive words in a text, and label the text as a whole. XLM-R-base is trained the same way for comparison.
3. **Patterns:** regular expressions catch fixed-format details such as phone numbers, emails and admission numbers.
4. **Decision rules:** written rules combine the model and pattern outputs into Allow, Redact or Block. If the model is not confident, the text is blocked rather than allowed. See [docs/decision-rules.md](docs/decision-rules.md).
5. **Evaluation:** how often each decision is right, how often sensitive details remain visible after redaction, how often safe text is blocked, and how results differ between English, Kiswahili and mixed text, with F1 scores for each model. Results are compared with Microsoft Presidio and with the patterns alone.

## Results

The final evaluation ran once, after the models, the seed and the decision threshold were fixed, on a held-out test set generated like the training data and on the hand-written test set.

| | Generated test set (134) | Hand-written test set (120) |
|---|---|---|
| Decisions right | 92.5% | 88.3% |
| Labeled detail occurrences left visible | 0.9% | 7.6% |
| Texts that should be allowed but were blocked | 2 of 42 | 0 of 40 |
| Exam and confidential texts blocked | 41 of 43 | 18 of 30 |

On the hand-written test set, 122 of the 132 labeled detail occurrences would not have been left visible, counting those in blocked texts, but exam and confidential content was recognized much less reliably than in generated text. On the hand-written set, Microsoft Presidio and the patterns alone each got 64.2% of decisions right. All results, the baselines, the review of mistakes and the limitations are in [results/README.md](results/README.md).

## Models and data

The tool uses seed 46 of each model, at the commits below, which were the ones evaluated. Each model repository also holds the other training runs, with seed 42 on its `main` branch, so load these models by commit (see [docs/model-choice.md](docs/model-choice.md)).

- Word-level model: [mlinzi-uoem/mlinzi-afroxlmr-tokens](https://huggingface.co/mlinzi-uoem/mlinzi-afroxlmr-tokens/tree/ff12898a6d7209acaafb8488f99307300caea7df), commit `ff12898a6d7209acaafb8488f99307300caea7df`
- Whole-text model: [mlinzi-uoem/mlinzi-afroxlmr-document](https://huggingface.co/mlinzi-uoem/mlinzi-afroxlmr-document/tree/55961f37d7695bee54742bc6897868a1a8c7abc9), commit `55961f37d7695bee54742bc6897868a1a8c7abc9`
- Dataset: [mlinzi-uoem/mlinzi-data](https://huggingface.co/datasets/mlinzi-uoem/mlinzi-data), tag `v1.0`

The hand-written test set is kept private.

## Repository layout

```
├── app/              Demo page: paste a message, see Allow, Redact or Block
├── data/             Templates and seed examples (the full dataset is on Hugging Face)
├── docs/             Labeling guide, decision rules and model choice
├── notebooks/        Google Colab notebooks for training and evaluation
├── results/          Every recorded evaluation, with its summary
├── src/mlinzi/       The Python package
└── tests/
```

The full dataset and trained models are stored on the Hugging Face Hub, not in this repository.

## Getting started

Requires Python 3.14 or later (tested with Python 3.14.10) and pip 25.1 or later.

```bash
git clone https://github.com/mlinzi-uoem/mlinzi-uoem.git
cd mlinzi-uoem
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -e .
python -m pip install --group dev
pytest
```

The demo and the tests need no token. The command-line tools for training and evaluation read `HF_TOKEN` from the environment and do not load `.env` themselves. Keep your token in `.env` (copied from `.env.example` and ignored by Git; never commit it) and export it before running them, for example:

```bash
set -a; source .env; set +a
```

### Running the demo

The demo runs on a CPU and downloads the chosen models (about 2 GB) the first time.

```bash
python -m pip install -e ".[train,demo]"
python app/app.py
```

Then open http://127.0.0.1:7860. Add `--share` for a temporary public link.

## Team

Deep Learners, University of Embu:

- Dr Faith Mueni Musyoka (project lead)
- Philemon Kipngetich
- Paul Mburu

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Everyone taking part is expected to follow the [Code of Conduct](CODE_OF_CONDUCT.md). To report a security problem, see [SECURITY.md](SECURITY.md).

## License

Code is licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE). The licenses for the dataset and the trained models are stated on their Hugging Face pages.
