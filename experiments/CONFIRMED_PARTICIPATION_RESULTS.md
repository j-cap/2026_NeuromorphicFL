# Confirmed CNN participation results

Original results: [`abc0e1259b3f6427415acadbb27b9a2167a13fc8`](https://github.com/j-cap/2026_NeuromorphicFL/commit/abc0e1259b3f6427415acadbb27b9a2167a13fc8).

**Decision: sufficient for manuscript consolidation. Freeze this experiment.** The completed study supports a transfer test of the full-participation CNN settings. It does not support a universal communication advantage over STC under partial participation. No further tuning or seed extension is needed for this scoped claim.

## Verification and comparison scope

All 15 validation pilots and 150 confirmation fits completed with finite outputs and no replacement seeds. Confirmation covers five methods, three participation fractions, ten paired partition/SGD seeds, and 1,800 rounds per fit. All methods transfer the same frozen CNN validation selections; no fraction-specific hyperparameter search is performed. The original participation seed pairs are reused, rather than represented as fresh seeds.

Independent verification checks 73 training/protocol source hashes, all 705 original CSV/JSON inputs, 270,000 confirmation round records, 4,650 saved evaluations, and the 4,500 pilot round records. It reconstructs returning-client and terminal synchronization costs from the actual sampling schedules and recorded server-frame lengths, and reproduces all seven numerical confirmation CSV products. It independently verifies 72 endpoint and 36 target contrasts, plus 12 descriptive worst-class contrasts. All original evidence remains unchanged.

Exactly 30 confirmation STC fits and three STC pilots are verified reuses. The original runtime, effective STC settings, source identities, data/sampling manifests, receipt hashes, and all numerical columns match the original evidence. The 120 remaining confirmation fits and 12 remaining pilots are new fits. Reused fit metadata is explicitly identified; original files are preserved.

No training or image loading is performed by this audit. Actual model reconstruction relies on source-pinned runner assertions and the recorded round flags/fingerprints; model checkpoints and wire journals are not committed.

## Fixed-round predictive performance and traffic

Accuracy is mean ± sample SD across ten seeds. Communication is arithmetic-mean conservative bidirectional unicast Gbit, including recipient copies, returning-client catch-up, and final synchronization of all fifty clients.

| Method | 100% accuracy [%] | Gbit | 20% accuracy [%] | Gbit | 10% accuracy [%] | Gbit |
|---|---:|---:|---:|---:|---:|---:|
| Event-FedAvg | 57.58 ± 0.35 | 3.411 | 56.88 ± 0.83 | 3.324 | 55.44 ± 0.94 | 2.938 |
| Ström-style | 57.50 ± 0.31 | 3.716 | 57.15 ± 1.23 | 3.423 | 56.18 ± 1.07 | 3.086 |
| STC | 56.69 ± 0.81 | 3.823 | 56.06 ± 0.90 | 2.304 | 53.95 ± 1.75 | 2.052 |
| EF-TopK | 57.54 ± 0.51 | 23.932 | 55.00 ± 1.30 | 5.825 | 49.16 ± 2.56 | 2.985 |
| FedAvg | 56.44 ± 0.51 | 118.531 | 56.14 ± 0.96 | 33.231 | 55.40 ± 1.17 | 17.243 |

With all 50 clients active, Event has the lowest final traffic and highest mean accuracy. Against STC, its paired cost saving is 10.8% [9.8, 11.7] and accuracy difference is +0.883 percentage points [0.277, 1.489]. This is a separate 50-client control; it does not replace the main paper’s ten-client CNN comparison.

At 20% participation, Event uses **44.3% more final traffic** than STC [43.0, 45.6]. At 10%, it uses **43.2% more** [42.2, 44.2]. STC is cheaper in all ten pairs at both partial fractions. Event’s final accuracy differences are +0.815 points [−0.013, 1.643] and +1.485 points [−0.003, 2.973]; neither interval establishes an accuracy advantage. Its test-CE differences are −0.0396 [−0.0629, −0.0164] and −0.0635 [−0.1193, −0.0078], respectively. Thus predictive loss and communication show a tradeoff.

Event uses 2.9% and 4.8% less final traffic than Ström-style pulses at the two partial fractions. Ström has higher mean accuracy at both and lower CE at 20%; these do not establish predictive dominance by Event. Against EF-TopK, Event uses 42.9% less traffic and gains 1.878 accuracy points at 20%, and uses 1.6% less traffic and gains 6.276 points at 10%. Against FedAvg, traffic savings are 90.0% and 83.0%, with final accuracy-difference intervals spanning zero.

## Traffic to the specified 50% accuracy target

All methods attain 50% in all ten runs at every fraction. Savings are computed from paired geometric-mean Event/reference cost ratios; negative savings mean more traffic for Event. Intervals are descriptive, unadjusted paired 95% Student-t intervals on log ratios.

| Participation | Reference | Event saving [%], 95% interval | Paired attainments |
|---|---|---:|---:|
| 100% | Ström-style | 35.3 [28.6, 41.4] | 10/10 |
| 100% | STC | 47.3 [43.1, 51.3] | 10/10 |
| 100% | EF-TopK | 89.8 [89.1, 90.4] | 10/10 |
| 100% | FedAvg | 98.3 [98.2, 98.5] | 10/10 |
| 20% | Ström-style | 20.4 [3.9, 34.1] | 10/10 |
| 20% | STC | 4.8 [-12.9, 19.7] | 10/10 |
| 20% | EF-TopK | 72.8 [67.8, 77.0] | 10/10 |
| 20% | FedAvg | 92.9 [91.7, 93.9] | 10/10 |
| 10% | Ström-style | 8.6 [-2.6, 18.5] | 10/10 |
| 10% | STC | -7.1 [-24.8, 8.0] | 10/10 |
| 10% | EF-TopK | 70.0 [64.7, 74.5] | 10/10 |
| 10% | FedAvg | 85.0 [83.8, 86.2] | 10/10 |

Event saves 47.3% against STC at the full-participation control. Under 20% and 10% participation, the Event/STC target-cost intervals both span no difference. Consequently, the partial study cannot support a resolved cost-to-accuracy advantage over STC, even though Event crosses at an earlier saved round in six pairs and the same round in four at each partial fraction.

At 20% participation, Event saves 20.4% [3.9, 34.1] versus Ström-style pulses. At 10%, the corresponding interval spans no difference. The advantages versus EF-TopK and FedAvg remain resolved.

First sampled crossings can be transient. At 55% accuracy and 10% participation, attainment is 10/10 for Event, 10/10 for Ström, 7/10 for STC, 0/10 for EF-TopK, and 9/10 for FedAvg. Final accuracy is at least 55% in only 6/10, 7/10, 3/10, 0/10, and 6/10 runs, respectively. Higher-target cost comparisons therefore need their paired attainment denominators and fixed-round quality alongside them.

## Synchronization cost and interpretation

Returning-client catch-up is reconstructed from each client’s last synchronized round, the ordered server-frame prefix, and the smaller of exact replay or a dense model checkpoint. This is independent of the saved cumulative counters.

| Participation | Event returning catch-up share [%] | Event terminal sync share [%] | Event operational Gbit | STC operational Gbit |
|---|---:|---:|---:|---:|
| 100% | 0.0 | 0.00 | 3.411 | 3.823 |
| 20% | 75.4 | 0.23 | 3.317 | 2.300 |
| 10% | 83.6 | 0.51 | 2.923 | 2.042 |

Returning-client catch-up, excluding the terminal synchronization, occupies approximately 75.4% and 83.6% of Event traffic at 20% and 10% participation. Including terminal catch-up gives approximately 75.7% and 84.1%. STC’s final-traffic advantage remains under operational accounting, so the ranking is not created by the final synchronization charge.

The lower participation fractions reduce active-client work as well as communication per round. Comparisons among methods within a fraction use matched work; the cross-fraction curves do not isolate participation at equal total computation.

## Manuscript recommendation

1. Retain the primary three-architecture result: lower unicast cost than the selected STC configuration at the specified full-participation accuracy targets.
2. Integrate this matched study as transfer of frozen settings to client sampling, with the 50-client full-participation control clearly identified.
3. Replace the earlier-setting participation curves, table, and robustness claims with these results. The earlier point’s advantage cannot be attributed to the newly selected CNN settings.
4. Report STC’s lower final traffic, Event’s lower test CE, unresolved partial Event/STC target costs, and the synchronization breakdown together.
5. State the dependence on participation and required quality. Avoid universal fastest-convergence, best-accuracy, or lowest-traffic claims.

The completed experiments are sufficient for this scope. Remaining work is consistent figure/table/text integration and editorial review, rather than more calibration or seed runs. The manuscript is unchanged in this analysis commit.

## Reproduce the independent audit

```bat
python experiments\confirmed_participation_confirmation_audit.py
python experiments\confirmed_participation_confirmation_audit.py --check
git add experiments/confirmed_participation_confirmation_audit.py experiments/CONFIRMED_PARTICIPATION_RESULTS.md experiments/results/confirmed_participation_v1/analysis_confirmation_independent_*
git commit -m "Audit confirmed-setting participation results"
git push origin main
```

The source, data, and original result files are never modified. The audit writes only its explicitly named independent derivatives.
