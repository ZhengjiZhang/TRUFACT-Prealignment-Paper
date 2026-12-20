# Source entry guide

Read README.md, docs/ARCHITECTURE.md, docs/STATUS.md and tests/README.md before
working on this curated release. Verify Git status and the actual diff first.
The shared computation lives in trufact_alignment and somaprint; keep it
independent of Qt. Cellpose runs in worker processes. Preserve run snapshots,
coordinate/index conventions and missing-statistic values. Read docs/PAPER_METHOD.md for the
paper defaults, assessment rule and shared count priorities.
Update the owning documentation when behavior changes and run relevant checks.
Tests on synthetic data, Qt widgets and extracted sources are different evidence
from independent biological validation. Do not infer excluded research modules
or internal development history from old source comments.
