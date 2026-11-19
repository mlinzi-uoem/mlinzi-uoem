# Notebooks

Thin Google Colab notebooks for GPU training and evaluation. Each notebook should only:

1. clone this repository and install it,
2. load a specific dataset version from the Hugging Face Hub,
3. call functions from `src/mlinzi/`, and
4. push the trained model to the Hugging Face Hub and save metrics to `results/`.

Colab's built-in Python is older than the version this project requires, so each notebook first creates a Python 3.14 environment.

Keep real logic in `src/mlinzi/` so it is tested and reviewed. Store tokens in Colab Secrets, never in the notebook, and clear outputs that show tokens or data before committing.
