# Commit IDs in the result files

Before the repository was made public, its history was rewritten to remove personal email addresses (from commit authors, and one address in an early version of a template, replaced with a fictional one) and a personal tool settings file (`.claude/settings.json`, with its entries in `.gitignore`). All other tracked file content was preserved, but most commits got new IDs, and one commit that changed only the settings file was dropped.

The result files in this folder record the commit IDs of the code that produced them, as they were when each result was saved. This table gives the matching commit in this repository for each of them. The documentation already uses the new IDs.

| Recorded commit | Commit in this repository | Recorded in |
|---|---|---|
| `af3bd5f730b52aaaf45118e41361783ce1b228a7` | `a8a13a6ebbf33492a7aa3e2ac59f206f5fe6f213` | `v1.0/afroxlmr-document-v1.0-seed42.json`, `v1.0/afroxlmr-document-v1.0-seed43.json`, `v1.0/afroxlmr-document-v1.0-seed44.json`, `v1.0/afroxlmr-document-v1.0-seed45.json`, `v1.0/afroxlmr-document-v1.0-seed46.json`, `v1.0/afroxlmr-tokens-v1.0-seed42.json`, `v1.0/afroxlmr-tokens-v1.0-seed43.json`, `v1.0/afroxlmr-tokens-v1.0-seed44.json`, `v1.0/afroxlmr-tokens-v1.0-seed45.json`, `v1.0/afroxlmr-tokens-v1.0-seed46.json`, `v1.0/xlmr-document-v1.0-seed42.json`, `v1.0/xlmr-document-v1.0-seed43.json`, `v1.0/xlmr-document-v1.0-seed44.json`, `v1.0/xlmr-document-v1.0-seed45.json`, `v1.0/xlmr-document-v1.0-seed46.json`, `v1.0/xlmr-tokens-v1.0-seed42.json`, `v1.0/xlmr-tokens-v1.0-seed43.json`, `v1.0/xlmr-tokens-v1.0-seed44.json`, `v1.0/xlmr-tokens-v1.0-seed45.json`, `v1.0/xlmr-tokens-v1.0-seed46.json` |
| `30139ab67799737bde09a9e0d8fd951a2b9a6575` | `a21f059f61a22978cd7d5ff483f090908b92bb37` | `threshold-v1.0.json` |
| `9b32ad0318781668b98887ea989486561f8d6e03` | `f79e88b45436a716f50f3ae9c3c1cd316754c2af` | `afroxlmr-document-v1.0-rc1.json`, `afroxlmr-tokens-v1.0-rc1.json`, `xlmr-document-v1.0-rc1.json`, `xlmr-tokens-v1.0-rc1.json` |
| `af6cbecedd87c967a3f834b8869ee4c513251b2c` | `3dc948230e0a6878eb8c2dbe63c9ad5834b95a75` | `final/baselines.json`, `final/preflight.json`, `final/runs.json`, `final/tool.json` |
| `61483866bea659989ca05c31c7a3473d88aa873b` ¹ | `ccd8adb9427784af5bbc72d519b2e347f134524c` | `presidio-baseline-v0.1.json` |
| `0a098dae2dbda0252c2575a253863a156920d061` ¹ | `936351a0cccb4437b72f87d3ff20912b1659962b` | `regex-baseline-v0.1.json` |
| `ce5f414b2a4fab4aa63a66b2705b7c009e075b41` | `4886bfc3b6dced5aeff654a9569bcb5186c8be62` | `smoke-test-v0.1.json` |

¹ These two results record the commit their work started from, which does not yet contain the baseline code. The code that produced them was added in the same commit as each result: `c215d33` for the regex baseline (`src/mlinzi/patterns.py`) and `19e06db` for the Presidio baseline (`src/mlinzi/presidio_baseline.py`). To reproduce them, use those commits. This was already so in the original history; the rewrite did not cause it.
