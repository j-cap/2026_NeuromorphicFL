# Event-FedAvg anonymous reproducibility supplement

This archive contains the frozen aggregate and per-seed evidence used for the
paper's central tables, figures, operator ablation, and alignment audit. It also
contains the scripts that regenerate those products and the implementation used
to check the paper's encoder equations. No repository history, account name,
email address, or public project URL is included.

From the source repository, create the deterministic submission archive with:

```bash
python paper/ijcnn2027/build_anonymous_supplement.py
```

The current headline is the closed three-architecture, five-method matrix:
compact CNN and ResNet-14 on CIFAR-10, and MLP on Fashion-MNIST. The archive
contains original results, rebuilt products and both current/previous builders,
with all declared targets, MLP censoring and the 85% Ström exception visible.
The separate 50-client compact-CNN participation extension adds 150 fresh fits
at 100%, 20% and 10% participation. Its calibrated configurations are transferred
unchanged; all returning-client and final synchronization costs are charged.
The archive includes its separate freeze, original results, independent audit
products, complete target coverage and paper builder. Accuracy intervals and
the unresolved/censored target comparisons remain explicit.
The participation output-reproduction profile includes every per-fit summary,
evaluation history and receipt. Its 165 large round-by-round reconstruction logs
are retained in the full research snapshot and declared by original hash under
`omitted_artifact_extras`; their numerical contents are not rewritten. Complete
raw-frame accounting audits require that full snapshot. Figure/table and paired
statistic reproduction uses the included original histories and summaries.
The M1/M3 revision also includes explicitly post-hoc 70/72/75% ResNet checks,
coverage for all five methods, supporting-audit protocols and revised table
fragments. Its input freeze references the included anonymous copies of the
prior manifests. No new fitting or parameter selection is performed.
The separate supplement.tex document contains the extended analysis, its
complete proofs, the historical alignment protocol/table and diagnostic
interpretation. The main paper retains concise encoder/communication bounds.
The relocation contract checks that the reviewed mathematical body and audit
discussion are preserved; smoothness and expected alignment remain assumptions.
The publication overview in Figure 1 also includes its native editable draw.io
master, deterministic vector-PDF/PNG exporter and both exports. Its diagrams
distinguish local encoder state from the model-synchronization loop. The
reproduction commands check these exports without loading experiment data.

The input manifests have an explicit anonymous artifact profile. One historical
training-only driver and one development report containing a machine-specific
example path are omitted; their original hashes are recorded under
omitted_artifact_extras. The third-panel manifest's reference to the previous
manifest hashes its anonymous copy. No numerical output or frozen scientific
source is rewritten. Full campaign-source audits require the full research
checkout; artifact checks hash every included input and reproduce the products.
Repository links in supporting prose are anonymized.

## Quick reproduction

Use Python 3.11 from the extracted archive root:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r paper/ijcnn2027/requirements-reproduction.txt
python paper/ijcnn2027/reproduce_anonymous.py --regenerate
```

The command reconstructs the machine-readable evidence, comparison plots,
main results table, alignment table, and kappa-reference sensitivity file. It
then checks the empirical prose against the frozen CSVs and executes the
theory-to-implementation contract tests. A successful run leaves no changes in
the generated products.

The archive-level checksum file can be checked independently with
`sha256sum -c MANIFEST.sha256` on Linux or with any SHA-256 utility on Windows.

## Scope

- `experiments/results/` contains the frozen campaign summaries, histories,
  paired comparisons, protocols, and the ResNet-14 per-seed companion files
  required by the builders.
- `paper/ijcnn2027/evidence/` contains normalized evidence tables.
- `paper/ijcnn2027/generated/` contains generated LaTeX table fragments.
- `paper/ijcnn2027/supplement.tex` and `supplementary/*.tex` form the separate
  supplementary analysis document. Compile from the paper directory with
  `latexmk -pdf -interaction=nonstopmode -halt-on-error supplement.tex`.
- `paper/ijcnn2027/figures/` contains the generated vector plots and the
  editable method diagram.
- `src/neuromorphicfl/` and `experiments/*.py` contain the communication-layer
  implementation and campaign entry points.

The archive supports exact regeneration of the reported analysis from the
committed numerical outputs. Full training reruns require the evidence
environment in `requirements-evidence.txt`, the public Fashion-MNIST and
CIFAR-10 datasets, and appropriate compute. Training can be statistically
reproduced across supported systems, but bitwise identity is not promised
across numerical libraries and hardware.

## Anonymity and submission use

The archive is intended for anonymous supplementary upload with the initial
submission. Do not add repository links, commit history, author names, account
names, or machine-specific paths before review. The archive builder performs a
text scan for known identity-bearing strings before writing the ZIP file.
