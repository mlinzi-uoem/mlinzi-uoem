# Results

Each file records one evaluation run with the dataset version, the code commit and the date, so results can be reproduced.

## Setup test

### Colab setup test on v0.1 (`smoke-test-v0.1.json`)

A check that the training path works end to end, not a model result. `notebooks/01-colab-setup-test.ipynb` trained AfroXLMR-base for word-level labeling on 100 examples from v0.1 (83 for training and 17 for validation, split by template) for 30 steps on a Tesla T4, then pushed the model to a private repository.

- Every step ran: checkout of the pinned commit, Python 3.14 and PyTorch 2.15 on the GPU, loading the data, training, evaluation and upload.
- Training loss fell from 2.34 to 0.39.
- All detail and token scores are 0. Most tokens are not sensitive details, so after a few seconds of training the model labels every token as `O`, which lowers the loss without finding any details yet. Scores from full training are reported separately.

## Baselines

### Regex patterns on v0.1 (`regex-baseline-v0.1.json`)

The patterns in `src/mlinzi/patterns.py` find email addresses, Kenyan phone numbers, admission numbers and national ID numbers.

| Measure | Score |
|---|---|
| Details the patterns are built for (email, phone, admission number, ID number): F1 | 1.00 |
| All sensitive details, including names and grades: recall | 0.42 |
| Decisions correct | 59.7% |
| Texts that needed Redact or Block but were allowed | 54.9% |
| Safe texts wrongly flagged | 0.0% |

How to read this:

- The patterns find every detail with a fixed format, but no names or grades, and they can never block exam papers or confidential documents. That is the gap the trained model has to close.
- The perfect score on fixed-format details is partly expected: the synthetic data uses the same formats the patterns were written for. Real text will be messier. The fair comparison is on the hand-written test set, in the final evaluation.
- Kiswahili scores lowest (recall 0.24), because more of the Kiswahili examples rely on names and confidential content rather than numbers.

### Microsoft Presidio on v0.1 (`presidio-baseline-v0.1.json`)

Presidio 2.2.366 with its default English spaCy model (`en_core_web_lg` 3.8.0), plus a recognizer for Kenyan phone numbers. Only the entities that match our labels are used: PERSON (student and staff names together), EMAIL_ADDRESS and PHONE_NUMBER. A detection counts if it overlaps a labeled detail of the same kind.

| Measure | Score |
|---|---|
| Names: recall / precision | 0.90 / 0.18 |
| Emails: F1 | 1.00 |
| Phone numbers: F1 | 0.99 |
| All sensitive details: recall | 0.67 |
| Decisions correct | 54.7% |
| Texts that needed Redact or Block but were allowed | 16.6% |
| Safe texts wrongly flagged | 51.4% |

How to read this:

- Presidio finds most names, but most of what it calls a name is not one. In English its detections are 96% correct; in Kiswahili only 13%, because the English model reads ordinary Kiswahili phrases such as "barua ya" or "Haya ni majalada" as names.
- As a result it flags half of all safe texts, which would make a redaction tool frustrating to use, and it still allows 17% of texts that needed action.
- Presidio has nothing for admission numbers, Kenyan ID numbers or grades, and cannot block exam papers or confidential documents.

## Comparison on v0.1

| Method | All details found (recall) | Needed action but allowed | Safe texts flagged |
|---|---|---|---|
| Regex patterns | 0.42 | 54.9% | 0.0% |
| Presidio | 0.67 | 16.6% | 51.4% |

The patterns are precise but miss most details; Presidio finds more but flags too much, especially in Kiswahili. Neither can block. The trained model has to do better on both sides at once.

