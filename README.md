# MLINZI-UoEm

**Detecting sensitive university information before it reaches AI tools.**

MLINZI-UoEm is a research prototype that checks English and Kiswahili text before university staff paste it into an external AI tool such as ChatGPT or Gemini. It finds sensitive details, such as student names, admission numbers and unreleased examination content, and returns one of three decisions:

| Decision | Meaning | Example |
|---|---|---|
| **Allow** | Nothing sensitive found; the text can be sent as it is. | "Explain precision and recall for my second-year students." |
| **Redact** | Personal details are replaced with numbered placeholders. | "Mary Wanjiku, STU-001, scored 72" becomes "[STUDENT NAME 1], [STUDENT ID 1], scored 72" |
| **Block** | The text should not be sent at all. | A draft of an examination that has not yet been sat. |

Each decision comes with a short reason, so the user understands why.

> **Status:** early development, private repository. This is a prototype for the AI Research Foundations for Higher Education Capstone Project Hackathon. It is **not** ready for use with real university information.

*Mlinzi* means "guard" in Kiswahili.

## Why this project

University staff increasingly use external AI tools for teaching, research and administrative work. When they paste in their work, they can share student records or examination materials with a third-party service without meaning to. Existing tools such as Microsoft Presidio detect common personal data, but their default setup is English-only and they are not designed to recognize university content such as unreleased examination questions. This prototype tests whether a small fine-tuned model can cover both gaps.

## Scope

**In scope:** a prototype model and demo that classifies synthetic English, Kiswahili and mixed text as Allow, Redact or Block, with redaction and a short reason.

**Out of scope:** deployment in universities, integration with external AI services or browsers, document or file uploads, a complete institutional gateway, and any real student, staff or institutional records.

## Approach

1. **Data:** about 1,200 synthetic examples generated from templates, reviewed by the team, with a separate hand-written test set. No real personal data is used.
2. **Model:** [AfroXLMR-base](https://huggingface.co/Davlan/afro-xlmr-base) fine-tuned for two tasks: marking sensitive words (token classification) and labeling the whole text (text classification). XLM-R-base is trained as a comparison.
3. **Patterns:** regular expressions catch fixed-format details such as phone numbers, emails and admission numbers.
4. **Decision rules:** written rules combine the model and pattern outputs into Allow, Redact or Block. If the model is not confident, the text is blocked rather than allowed. See [docs/decision-rules.md](docs/decision-rules.md).
5. **Evaluation:** precision, recall and F1 for each decision, leak rate after redaction, and results reported separately for English, Kiswahili and mixed text, compared against Presidio and pattern-only baselines.

## Repository layout

```
├── app/              Gradio demo (also used for the Hugging Face Space)
├── baselines/        Presidio and pattern-only baselines
├── data/
│   ├── templates/    Templates used to generate synthetic examples
│   └── seed/         Small hand-checked seed set
├── docs/             Labeling guide, decision rules, dataset and model cards
├── notebooks/        Thin Colab notebooks for GPU training
├── results/          Metrics and confusion matrices for each run
├── src/mlinzi/       The Python package
└── tests/
```

The full dataset and trained models are stored on the Hugging Face Hub, not in this repository.

## Getting started

Requires Python 3.14 or later (we use **Python 3.14.10**) and pip 25.1 or later. Python 3.14 is the newest version that every part of the project supports; Python 3.15 is not supported yet because Microsoft Presidio, used for the baseline, requires Python below 3.15. Google Colab's built-in Python is 3.13, so the Colab notebooks create a Python 3.14 environment at the start of each session.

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

Copy `.env.example` to `.env` and add your own Hugging Face token. Never commit `.env`.

## Team

Deep Learners, University of Embu:

- Dr Faith Mueni Musyoka (project lead)
- Philemon Kipngetich
- Paul Mburu

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Everyone taking part is expected to follow the [Code of Conduct](CODE_OF_CONDUCT.md). To report a security problem, see [SECURITY.md](SECURITY.md).

## License

Code is licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE). The license for the dataset and trained models will be stated on their Hugging Face pages when they are released.

## Citation

If you use this work, please cite it using the information in [CITATION.cff](CITATION.cff).
