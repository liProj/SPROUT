# Release validation

Prepared on 2026-11-29.

- All 20 Python files passed syntax parsing.
- Five unit tests passed: binary/multiclass predictions, support-label separation across stages, zero-support behaviour, inductive pool/query separation, and the balanced Neem validation split.
- A synthetic 80-image manifest with relative paths was created, cached features were loaded, and the inductive evaluation command produced all nine expected output stages/baseline rows.
- The original core.py, knowledge.py, leafview.py and runner.py are byte-for-byte unchanged.
- Release files were checked for personal absolute paths, credential literals and Chinese text; none were found.
- The archived main-result summary agrees with the reported five-seed Neem and Tulsi means.

These checks do not constitute a new full-dataset evaluation. Feature extraction and the benchmark grids were not rerun for this release. Changes are limited to portable paths, a CPU/device option for feature extraction, command-line preparation/evaluation helpers, tests and English documentation.
