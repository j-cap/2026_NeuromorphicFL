# Calibrated participation study: manuscript integration

The 2026-11-30 integration replaces the historical three-method P20 figure and
paragraph with the completed five-method, ten-seed compact-CNN extension.
Original results are commit 0961db52a760865dc1d922b7a146210cb9ef6702; the
independent audit is 09b9d939175dbd039cbc186f17613c6cdee8383e in the research
repository. The authoritative manuscript base is paper main
0d982ed36f8575275688ddba70614cc64325011c. No additional training is needed.

## Scientific scope

Fifty registered clients, active populations 50/10/5, five methods, ten common
seeds and 1,800 rounds give 150 new complete finite fits. Configurations were
calibrated for the compact CIFAR-10 CNN and transferred unchanged, without
participation-specific retuning. Keep this extension distinct from the earlier
ten-client, three-architecture matrix. Compact-CNN historical calibration
budgets/criteria differ across methods; the ResNet and MLP panels remain the
common-budget calibration comparisons.

Primary traffic is conservative bidirectional unicast: initialization to all
clients, update uploads, selected-client requests, current native server frames,
actual returning-client replay or smaller exact dense checkpoint, and hypothetical
final exact synchronization of all clients. The final catch-up is charged once
if stopping at a saved round, not repeatedly during training. Requests belong
to physical uplink in this extension; older main-panel direction tables place
them in synchronization/control. Total accounting is consistent.

Event has the lowest final total traffic for every seed pair against every
reference at all three fractions and the highest mean final accuracy.
Final paired savings versus STC are 9.4% [8.6,10.2] at 20% participation and
4.0% [2.6,5.5] at 10%. Against Ström they are 5.5% [4.5,6.4] and 4.6% [2.6,6.6].
Partial-participation accuracy intervals against the compressed references span
zero; competitive observed accuracy does not establish equivalence or predictive
dominance. CE favors EF-TopK in mean under partial participation.

Every method reaches the declared 50% target in 10/10 runs at every fraction.
The 20% STC comparison at 50% and Ström comparison at 45% remain unresolved.
At 10%, 55%-target hits are Event 9, Ström 10, STC 7, EF-TopK 8 and Dense 0;
corresponding compressed-reference ratios use 9/6/7 common-hit pairs. Missing
targets remain censored. First saved crossings need not be stable. Methods are
compute-matched within a fraction; fractions use different total local work.

## Manuscript and products

- New text, figure caption and table cells are dark green through
  `participationRev`/`participationColor`. Earlier blue/orange revisions remain.
  Empty `coreColor`, `mlpColor` and `participationColor` for a clean copy.
- Abstract, contribution statement, exact catch-up specification, experimental
  protocol, results, limitations and conclusion include the new extension.
- A three-panel vector figure shows test accuracy versus total unicast cost
  at all fractions, with all five methods. Bands are sample SD, not confidence
  intervals. The companion rounds plot remains available in the artifact.
- A generated fifteen-row table reports every final accuracy, test CE and
  total traffic. Bold marks best means, without implying statistical superiority.
- Five machine-readable paper tables preserve endpoints, all 72 paired endpoint
  contrasts, all 36 target contrasts, target coverage/final attainment, and mean
  trajectories. The existing scientific results are not overwritten.
- A separate `calibrated_participation_freeze.json` pins all 712 original study
  files and seven independent-audit products. The original CIFAR and MLP freezes
  are preserved. The builder reconstructs results from per-fit summaries and
  histories and reconciles them against both original and independent statistics.
- Research and anonymous reproduction include this builder and evidence. The
  anonymous supplement ships the frozen participation results, without rewriting
  original numerical outputs. Full source/model audits remain a research-checkout
  task; paper regeneration loads no images and runs no training.
  For compact output reproduction, its 165 large per-round reconstruction logs
  are declared by hash in the anonymous manifest and remain in the full research
  snapshot; all per-fit summaries, evaluation histories and receipts are included.

## Regenerate locally

From Windows Command Prompt in the research checkout:

```bat
cd C:\Users\WeberJ\2026_NeuromorphicFL
conda activate neuromorphicfl-resnet14
git pull --ff-only
python paper/ijcnn2027/build_calibrated_participation.py
python paper/ijcnn2027/build_calibrated_participation.py --check
python paper/ijcnn2027/check_manuscript_claims.py
git add paper/ijcnn2027/figures/calibrated_participation_*.pdf paper/ijcnn2027/generated/calibrated_participation_results.tex paper/ijcnn2027/evidence/calibrated_participation_*.csv
git diff --cached --check
git commit -m "Regenerate calibrated participation paper products"
git push origin main
```

The products are already generated. An identical rebuild creates nothing to
commit. The separate audit command below is read-only and checks all raw rounds,
source hashes and original statistics without new model evaluation:

```bat
python experiments/calibrated_participation_confirmation_audit.py --check
```

For product synchronization to a sibling paper checkout, after pulling both:

```bat
copy /Y paper\ijcnn2027\figures\calibrated_participation_*.pdf ..\2026_NeuromorphicFL_Paper\figures\
copy /Y paper\ijcnn2027\generated\calibrated_participation_results.tex ..\2026_NeuromorphicFL_Paper\generated\
git -C ..\2026_NeuromorphicFL_Paper add figures/calibrated_participation_*.pdf generated/calibrated_participation_results.tex
git -C ..\2026_NeuromorphicFL_Paper diff --cached --check
git -C ..\2026_NeuromorphicFL_Paper commit -m "Update calibrated participation paper products"
git -C ..\2026_NeuromorphicFL_Paper push origin main
```

The paper repository remains authoritative for manuscript edits. Product
synchronization does not replace its `main.tex`. The reproducibility manifest
records the deliberate integration; the completed study freezes remain fixed.
