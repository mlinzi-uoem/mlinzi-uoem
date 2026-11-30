# Results

Each file records one evaluation run with the dataset version, the code commit and the date, so results can be reproduced.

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
