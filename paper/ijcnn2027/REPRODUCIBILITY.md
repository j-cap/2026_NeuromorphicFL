# Current manuscript reproduction (2026-11-30)

The current main paper uses build_three_architecture.py with the compact-CNN,
ResNet-14 and Fashion-MNIST MLP confirmation CSVs. Current Windows regeneration,
commit/push and paper-sync commands are in THREE_ARCHITECTURE_CONSOLIDATION.md.
The old calibrated_core_freeze.json and its products remain unchanged; the
new three_architecture_freeze.json locks the MLP inputs and prior freeze.
The reproducibility driver rebuilds/checks both sets of products, historical
figures, theory and prose claims without training. New integration text is
orange and earlier blue edits remain. NumPy/Matplotlib suffice for the new
builder; no images, Torch or saved training checkpoints are loaded.

The separate 50-client calibrated participation extension is rebuilt by
build_calibrated_participation.py. It adds 150 fresh fits, a three-fraction
communication/accuracy figure, an all-method endpoint table and complete paired
effects/target coverage. Its separate freeze pins 719 original/audited files,
without changing the earlier CIFAR or MLP freezes. New manuscript text is dark
green. Regeneration, commit/push and paper synchronization commands are in
CALIBRATED_PARTICIPATION_INTEGRATION.md. Both standard and anonymous reproduction
check the new builder and its predictive/target-specific qualifications.

The M1/M3 revision adds build_quality_audit_revision.py: twelve explicitly
post-hoc higher-accuracy ResNet contrasts, full target coverage, and source-derived
supporting-study protocol records. Its 52-input freeze preserves the original
results, previous freezes and unchanged historical table cells. Revised source
and new target cells are purple. See M1_M3_REVISION.md for the scope and complete
regeneration/commit/push commands. The original predeclared targets remain intact.

M2 separates the concise encoder properties in main.tex from the standalone
supplement.tex analysis document. The latter preserves all reviewed proofs,
alignment definitions and historical alignment results. The relocation contract
checksums the original analysis and discussion, allowing only the results
cross-reference to change. Both standard and anonymous checks include the new
source files; reproduce.py --compile builds and validates both documents.
New/reworked M2 text is crimson. See M2_ANALYSIS_SUPPLEMENT.md for details.

Figure 1 is exported by build_protocol_overview.py from the native editable
figures/event_fedavg_overview.drawio master. Both PDF and PNG exports are
checked byte for byte, with font-size and label-fit validation. No numerical
campaign input is read or modified. Earlier protocol drawings and builders
remain unchanged. Standard and anonymous reproduction include the new diagram;
FIGURE1_REDESIGN.md supplies export and commit/push commands.

# IJCNN reproducibility guide

This guide distinguishes two reproducibility levels. The submission gate uses
the first level: a clean checkout must rebuild every central table and figure
from the committed, frozen experiment outputs. Full training reruns are the
second level and remain manual because they are computational campaigns, not
ordinary document checks.

## Artifact-level reproduction

Use Python 3.11 from the repository root:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r paper/ijcnn2027/requirements-reproduction.txt
python paper/ijcnn2027/reproduce.py --regenerate --strict-environment
git diff --exit-code -- \
  paper/ijcnn2027/evidence/ \
  paper/ijcnn2027/figures/ \
  paper/ijcnn2027/generated/
```

The command regenerates the paper evidence products, two vector figures, the
headline table, and the alignment-factorial table. It checks every empirical
prose claim against the source CSVs, exercises the theory/implementation
contract, validates the Actions policy, and verifies SHA-256 hashes for the
frozen sources, products, manuscript, and central implementation.

To include a manuscript compile, install `latexmk`, `pdfinfo` (Poppler), and a
LaTeX distribution containing the standard IEEE dependencies, then run:

```bash
python paper/ijcnn2027/reproduce.py --compile --strict-environment
```

The compile step checks main.tex and supplement.tex separately, enforcing the
ten-page main-paper contract and rejecting overfull boxes or unresolved
citations/references in either document. Both PDFs undergo the existing
anonymity, PDF structure, page size, font embedding and AI-disclosure checks.

## Full experiment reproduction

The numerical campaign environment is pinned separately:

```bash
python -m pip install -r paper/ijcnn2027/requirements-evidence.txt
```

One Fashion-MNIST held-out point can be rerun with:

```bash
PYTHONPATH=src python experiments/final_baseline_point.py \
  --architecture mlp --method event \
  --partition-seed 2500 --train-seed 72500 --tag eval
```

The complete Fashion-MNIST, CIFAR-10, P8, T4, P11, and P12 matrices are encoded in
their manual-only GitHub Actions workflows. Run them only intentionally from
the Actions tab and retain their per-seed products before aggregating. The P11
campaign can also be reproduced one factorial cell at a time with
`experiments/p11_alignment_factorial.py`. Source configurations and decisions
are recorded in the corresponding evidence and audit documents, including
`P11_ALIGNMENT_FACTORIAL.md`. P12 can be validated or run one point at a time
with `experiments/p12_headline_ten_seed.py`; its frozen matrix and result audit
are in `P12_HEADLINE_TEN_SEED_PROTOCOL.md` and
`P12_HEADLINE_TEN_SEED_RESULTS.md`.

The P12 campaign is a historical supporting authority, superseded for the
current CIFAR headline by the two calibrated core panels. The P1,
P3, and P8 artifacts remain the historical selection and audit trail.
The P8 like-for-like rerun reproduced two of three seeds exactly; seed 3500
followed a different last-bit threshold branch on a later execution platform.
Accordingly, artifact-level reproduction is byte-exact, while a fresh training
rerun is expected to be statistically consistent rather than guaranteed
bitwise identical across platforms.

## Updating the freeze

Do not update the checksum manifest to make an unexplained difference pass.
After an intentional, reviewed change, regenerate all products, inspect the
diff, run the claim and manuscript checks, and only then accept the new bytes:

```bash
python paper/ijcnn2027/reproduce.py --regenerate --update-manifest
python paper/ijcnn2027/reproduce.py --compile
```

P10 must tag the exact commit whose PDF is uploaded to the submission system;
an earlier planning or reproducibility commit must not be labeled as submitted.
