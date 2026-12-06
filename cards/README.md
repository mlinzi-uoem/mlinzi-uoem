# Hugging Face cards

The source of the README pages of the project's repositories on the Hugging Face Hub. Edit them here, through a pull request, then upload the changed card to the `main` branch of its repository, for example:

```bash
hf upload mlinzi-uoem/mlinzi-afroxlmr-tokens cards/mlinzi-afroxlmr-tokens.md README.md --commit-message "Update the model card"
hf upload mlinzi-uoem/mlinzi-data cards/mlinzi-data.md README.md --repo-type dataset --commit-message "Update the dataset card"
```

| Card | Repository |
|---|---|
| `mlinzi-afroxlmr-tokens.md` | [mlinzi-uoem/mlinzi-afroxlmr-tokens](https://huggingface.co/mlinzi-uoem/mlinzi-afroxlmr-tokens) |
| `mlinzi-afroxlmr-document.md` | [mlinzi-uoem/mlinzi-afroxlmr-document](https://huggingface.co/mlinzi-uoem/mlinzi-afroxlmr-document) |
| `mlinzi-xlmr-tokens.md` | [mlinzi-uoem/mlinzi-xlmr-tokens](https://huggingface.co/mlinzi-uoem/mlinzi-xlmr-tokens) |
| `mlinzi-xlmr-document.md` | [mlinzi-uoem/mlinzi-xlmr-document](https://huggingface.co/mlinzi-uoem/mlinzi-xlmr-document) |
| `mlinzi-data.md` | [mlinzi-uoem/mlinzi-data](https://huggingface.co/datasets/mlinzi-uoem/mlinzi-data) |

Uploading a card adds a commit to `main`. It does not change the model files on the `seed-*` branches, or the commits that the results and `docs/model-choice.md` refer to.

The model cards carry the MIT copyright and permission notices of their base models, as the MIT license asks, since the base models' Hugging Face repositories have no separate license file: AfroXLMR-base's from its project, afro-maft, and XLM-R-base's from fairseq, where it was first released.
