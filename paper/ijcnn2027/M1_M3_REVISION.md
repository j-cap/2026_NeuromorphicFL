# M1/M3 revision: later-quality ResNet checks and supporting-audit protocols

The 2026-11-30 revision addresses M1 and M3 of the AK-informed review using
existing, frozen results. The manuscript base is paper commit
5bc596681388c155f7db22f13cf1b7ecf28f95fa, mirrored at research commit
63af78bcfeec78618492735eae49ef32d10ef86e. No method is retrained, retuned or
replaced. Original result files, the primary builders/products and their
scientific freezes remain unchanged.

## M1: communication at later ResNet quality

The original 45/50/55% CIFAR targets remain predeclared. Additional 70/72/75%
ResNet targets are explicitly post-hoc checks of the same selected ten-seed
histories, with the original first-saved-crossing, censoring and paired
log-ratio interval rules. They are not new confirmatory targets or new fits.
The selected ResNet points are Event event_t0p01_q0p0025, STC stc_u1_d1_g4,
and EF-TopK ef_topk_p0p01_g4.

| Target | Event/STC hits | Common pairs | Event saving vs STC, descriptive 95% interval |
|---|---|---:|---:|
| 70% | 10/10; 10/10 | 10 | 4.9% [-1.6,11.0] |
| 72% | 10/10; 10/10 | 10 | 1.8% [-4.4,7.7] |
| 75% | 8/10; 10/10 | 8 | -1.9% [-10.0,5.6] |

None of these intervals resolves an Event cost advantage over STC. At 75%,
EF-TopK also reaches the target in ten runs, while Ström and Dense have no hits.
Event saves 49.2% [46.0,52.2] versus EF-TopK on the eight common-hit pairs.
The artifact includes all twelve late-target contrasts, with coverage/final
attainment/missing-seed records for all five methods. Missing ratios are never
reported as zero cost.

The middle-target table is extended by three post-hoc STC rows. The abstract,
target definition, results and conclusion distinguish the early/predeclared
target advantage from higher-quality ResNet uncertainty and fixed-horizon
traffic savings. The original target plots and all their numerical products
remain preserved; the new evidence is tabulated without changing their scope.

## M3: actual supporting-study designs

The supporting audits retain their historical operators, settings and traffic
accounting, separate from the current calibrated full-horizon comparisons.
The new protocol records are extracted from frozen source defaults, experiment
configuration keywords, original summaries and the P15 selection record.

- Alignment audit: Fashion-MNIST MLP, ten clients, ten seeds, 150 rounds,
  threshold .025, initial quantum .005, exponent .1, leakage .999, scale 100,
  local learning rate .1, L2 .0001, batch 32, initialization scale .5.
  IID/strong partitions and one/five local steps form four cells. Each seed has
  31 checkpoints, at round one and every five rounds, reconstructed in separate
  replays. Full reference gradients use all 6,000 training images per client.
  SDs describe ten seed-level summaries, rather than 310 independent samples.
- Operator audit: compact CIFAR CNN, ten clients, ten seeds, 120 rounds,
  threshold .025, quantum .005, exponent .2, leakage .999, scale 100,
  learning rate .05, L2 .0005, five steps, batch 32, initialization scale one.
  Development partition 2400 selects variant thresholds by closeness to reference
  log traffic, with training CE as tie breaker. The memoryless variant uses .01;
  the reference and subtractive variant use .025. The 11.64-point contrast is
  described as a calibrated, traffic-matched comparison.

The alignment table is introduced after its experimental protocol; the
operator table uses bottom placement near its discussion. Revised captions
state horizons and seed-level summarization. Every original numeric table cell
is preserved. The empirical audit discussion is condensed without changing its
statistics or conditional-expectation qualifications.

## Revision color and reproducibility

New/rewritten text, target-table caption and post-hoc cells are purple through
qualityAuditRev/qualityAuditColor (RGB 115,35,145). Earlier blue, orange and
green changes remain. Empty qualityAuditColor, participationColor, mlpColor
and coreColor for a clean submission copy.

The standalone builder is paper/ijcnn2027/build_quality_audit_revision.py.
Its 52-input freeze references the prior core/MLP freezes and original
supporting-study files. Full checks also validate those 480/866 prior inputs.
The builder emits three evidence CSVs and three revised table fragments, and
checks that the supporting tables' numeric bodies are unchanged. Both normal
and anonymous reproduction include the new products; no dataset images or
training checkpoints are loaded.

## Regenerate locally

Windows Command Prompt, research checkout:

```bat
cd C:\Users\WeberJ\2026_NeuromorphicFL
conda activate neuromorphicfl-resnet14
git pull --ff-only
python paper/ijcnn2027/build_quality_audit_revision.py
python paper/ijcnn2027/build_quality_audit_revision.py --check
python paper/ijcnn2027/check_manuscript_claims.py
git add paper/ijcnn2027/generated/review_m1_m3_*.tex paper/ijcnn2027/evidence/review_m1_m3_*.csv
git diff --cached --check
git commit -m "Regenerate M1 M3 manuscript analysis"
git push origin main
```

The products are already generated; an identical rebuild creates nothing to
commit. To synchronize regenerated tables to a sibling paper checkout:

```bat
copy /Y paper\ijcnn2027\generated\review_m1_m3_*.tex ..\2026_NeuromorphicFL_Paper\generated\
git -C ..\2026_NeuromorphicFL_Paper add generated/review_m1_m3_*.tex
git -C ..\2026_NeuromorphicFL_Paper diff --cached --check
git -C ..\2026_NeuromorphicFL_Paper commit -m "Update M1 M3 manuscript tables"
git -C ..\2026_NeuromorphicFL_Paper push origin main
```

The paper repository remains authoritative for main.tex. Product regeneration
does not replace its manuscript source.
