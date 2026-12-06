# Notebooks

| Notebook | What it does |
|---|---|
| `01-colab-setup-test.ipynb` | Checks the full training path on 100 examples: clone, Python 3.14 setup, load data, train a few steps, push a test model. |
| `02-train-v1.ipynb` | Trains AfroXLMR-base and XLM-R-base on both tasks on v1.0 with five seeds each, saves every run's model (the chosen seed on the main branch, the others on a branch per seed) and summarizes the validation scores across seeds. |
| `03-tune-threshold.ipynb` | Runs the chosen models on the v1.0 validation set, scores each risk threshold by the rule in `docs/decision-rules.md`, and records the chosen threshold. |
| `04-final-evaluation.ipynb` | Runs the final evaluation once on both test sets: the tool with its threshold and rules, all 20 recorded runs on their raw predictions, and the baselines. Saves `results/final/`. |

Google Colab notebooks for GPU training and evaluation. Each notebook should only:

1. clone this repository and install it,
2. load a specific dataset version from the Hugging Face Hub,
3. call functions from `src/mlinzi/`, and
4. push the trained model to the Hugging Face Hub and save metrics to `results/`.

Colab's built-in Python is older than the version this project requires, so each notebook first creates a Python 3.14 environment.

Keep real logic in `src/mlinzi/` so it is tested and reviewed. Store tokens in Colab Secrets, never in the notebook, and clear outputs that show tokens or data before committing.
