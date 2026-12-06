# Notebooks

Google Colab notebooks for GPU training and evaluation, run in this order:

| Notebook | What it does |
|---|---|
| `01-colab-setup-test.ipynb` | Checks the full training path on 100 examples: clone, Python 3.14 setup, load data, train a few steps, push a test model. |
| `02-train-v1.ipynb` | Trains AfroXLMR-base and XLM-R-base on both tasks on v1.0 with five seeds each, saves every run's model (seed 42 on each repository's main branch, seeds 43 to 46 on the branches `seed-43` to `seed-46`) and summarizes the validation scores across seeds. |
| `03-tune-threshold.ipynb` | Runs the chosen models on the v1.0 validation set, scores each risk threshold by the rule in `docs/decision-rules.md`, and records the chosen threshold. |
| `04-final-evaluation.ipynb` | Runs the final evaluation once on both test sets: the tool with its threshold and rules, all 20 recorded runs on their raw predictions, and the baselines. Saves `results/final/`. |

Colab's built-in Python is older than the version this project requires, so each notebook first creates a Python 3.14 environment.

## Rerunning the notebooks

The notebooks record how the v1.0 results were produced. They were written while the repository, models and dataset were private, so they ask for two Colab secrets: `GITHUB_TOKEN`, to clone the repository, and `HF_TOKEN`, to read from and push to the `mlinzi-uoem` organization on the Hugging Face Hub. Now that these are public:

- Each notebook starts with a `REF` setting: the full 40-character commit of this repository to run.
- Every notebook reads both secrets. Any fine-grained GitHub token with read-only access to public repositories works as `GITHUB_TOKEN`, and any Hugging Face token can read the public models and dataset.
- `01` pushes a setup-test model and `02` pushes the training runs, to private repositories in `mlinzi-uoem`, and both stop if a repository is public. To train your own, change those repository names to private repositories in your own account or organization, with a token that can write to them.
- `03` and `04` save their results in the notebook session, without pushing to the Hub.
- `04` is a record of the one final evaluation and cannot be rerun outside the team: its preflight checks access to the private hand-written test set, every scoring step reads both test sets, and it refuses to replace the results already in `results/final/`.

## Writing a notebook

Each notebook should only:

1. clone this repository and install it,
2. load a specific dataset version from the Hugging Face Hub,
3. call functions from `src/mlinzi/`, and
4. push the trained model to the Hugging Face Hub and save metrics to `results/`.

Keep real logic in `src/mlinzi/` so it is tested and reviewed. Store tokens in Colab Secrets, never in the notebook, and clear outputs that show tokens or data before committing.
