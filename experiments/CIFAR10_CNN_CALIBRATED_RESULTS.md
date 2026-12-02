# Common-budget CIFAR-10 CNN: calibration and ten-seed confirmation

Results commit: `6f938a0478d84ae3ba8325440deddbe35f2675c7`.

All 90 screening fits, 15 continuations, and 50 fresh confirmation fits are complete. Each method used the same maximum calibration budget and validation-CE selection rule. All five methods reach all three specified accuracy targets in all ten confirmation runs.

Event-FedAvg retains a clear communication advantage at the specified accuracy targets. At round 1,800, its total traffic is close to STC and Ström, while Ström has higher final accuracy. These results support target-specific communication efficiency and replace the earlier CNN headline.

## Selected settings

| Method | New setting | Earlier CNN setting |
|---|---|---|
| Event-FedAvg | Threshold 0.025, initial quantum 0.005, decay exponent 0.2 | Threshold 0.05, initial quantum 0.01, exponent 0.2 |
| Ström-style | Threshold 0.025, native gain 0.1 | Threshold 0.05, native gain 0.1 |
| FedAvg | Initial gain 2, decay exponent 0.3 | Initial gain 4, exponent 0.3 |
| STC | Upload/download retention 1, gain 2 | Same |
| EF-TopK | Global retention 1%, gain 2 | Retention 5%, gain 1 |

All settings minimize validation CE among the promoted full-horizon candidates; traffic and configuration identifier break ties. The test set is excluded from selection. The grids include the historical settings, but the earlier outcomes were not reused. Ten new paired partition/SGD seeds provide the confirmation; the dataset itself has been studied previously.

## Fixed-round predictive performance and communication

Accuracy is mean ± sample standard deviation over ten seeds. Costs are arithmetic means of total bidirectional unicast traffic, including recipient copies. Lower CE is better.

| Method | Final accuracy [%] | Test CE | Upload [Gbit] | Downlink [Gbit] | Total [Gbit] |
|---|---:|---:|---:|---:|---:|
| Event-FedAvg | 57.09 ± 0.49 | 1.276 | 0.131 | 0.629 | 0.760 |
| Ström-style | 57.88 ± 0.96 | 1.242 | 0.134 | 0.636 | 0.770 |
| STC | 56.80 ± 0.95 | 1.287 | 0.379 | 0.386 | 0.765 |
| EF-TopK | 57.54 ± 0.89 | 1.238 | 0.157 | 1.304 | 1.461 |
| FedAvg | 56.41 ± 0.79 | 1.254 | 11.849 | 11.857 | 23.706 |

Paired 95% intervals are descriptive and unadjusted. Savings use within-seed geometric cost ratios, so they need not equal a ratio of the table means.

| Reference | Event final traffic saving [%] | Event accuracy difference [percentage points] |
|---|---:|---:|
| Ström-style | 1.29 [0.16, 2.40] | -0.789 [-1.467, -0.111] |
| STC | 0.64 [-0.15, 1.43] | +0.284 [-0.326, +0.894] |
| EF-TopK | 47.99 [47.62, 48.36] | -0.447 [-1.038, +0.144] |
| FedAvg | 96.80 [96.77, 96.82] | +0.677 [+0.156, +1.198] |

The final Event/STC cost interval includes parity. Event uses fewer final bits in 7/10 STC pairs and 9/10 Ström pairs, rather than every pair. Ström’s final accuracy advantage is 0.789 percentage points [0.111, 1.467]; its test CE is also lower. EF-TopK has the lowest mean test CE, while Ström has the highest mean accuracy.

Against STC, Event reduces upload traffic by 65.5% but increases replicated downlink traffic by 63.1%, leaving a 0.64% total saving estimate. Logical-broadcast accounting would give a 53.7% saving, but is supplementary and does not replace the primary unicast comparison.

## Communication to specified accuracy

All rows use ten paired runs with both methods reaching the target. Entries are Event’s paired percentage traffic saving [95% interval].

| CIFAR-10 accuracy target | vs Ström | vs STC | vs EF-TopK | vs FedAvg |
|---|---:|---:|---:|---:|
| 45% | 8.2 [7.3, 9.0] | 15.9 [8.3, 22.8] | 54.7 [47.8, 60.6] | 97.1 [96.7, 97.4] |
| 50% | 28.6 [25.7, 31.4] | 34.5 [27.7, 40.7] | 64.5 [60.0, 68.5] | 98.1 [98.0, 98.2] |
| 55% | 19.9 [7.4, 30.7] | 22.4 [5.8, 36.0] | 58.4 [51.3, 64.4] | 98.3 [98.0, 98.6] |

At 50% accuracy, Event uses fewer bits than every reference in every paired seed. Its mean first saved crossing is round 198, compared with 264 for Ström, 270 for STC, 276 for EF-TopK, and 312 for FedAvg. Event is earlier than Ström and FedAvg in all ten pairs and earlier than STC and EF-TopK in nine, with one tie. The comparisons use saved evaluations every 60 rounds.

At 55%, the cost-saving direction holds in 8/10 Ström pairs and 7/10 STC pairs; the paired mean-saving intervals remain positive. These are first saved crossings and do not require sustained accuracy above the target.

## Consequences for the manuscript

- Replace the old CNN accuracy-target savings: the STC saving at 50% accuracy changes from 57.8% to 34.5%, and EF-TopK from 95.8% to 64.5%. The Ström saving is 28.6%.
- Replace the CNN endpoints, selected-parameter column, and CNN curves in the three-architecture figures. All new CNN contrasts at the specified targets have ten successful paired runs; the former CNN/FedAvg 55% exception no longer applies.
- Remove claims of a resolved final-traffic advantage over CNN STC, superiority in every seed pair, or the largest CNN mean final accuracy. The unchanged ResNet and MLP evidence retains its own target- and quality-specific scope.
- Emphasize communication to specified predictive accuracy. The new CNN reaches 50% in fewer saved rounds, but that does not establish a general faster-convergence claim across architectures or targets.
- The existing 50-client participation study uses four superseded CNN configurations. It remains evidence for those earlier settings; it does not confirm participation robustness of the new validation-selected configurations. It can be retained as a clearly labelled earlier-setting study, or repeated if the paper is to claim robustness of the new settings.
- No further CNN seeds or additional tuning are required to close this comparison. Changes to other experimental settings should be driven by the desired claim, not by whether they restore the previous ranking.

## Verification and reproducibility

The independent audit verifies 49 training-source hashes, all 155 stage identities/manifests, all 620 raw stage CSV hashes, every saved cumulative communication checkpoint and model fingerprint, all 15 exact continuation prefixes, independent promotion/selection from raw validation evaluations, and paired endpoint/target intervals. A temporary reconstruction reproduces all nine original numerical products. Original evidence is unchanged; no images or training checkpoints are accessed.

There are 171,000 saved stage-round records, including duplicated screening prefixes in the continuation files. The unique budget is 72,000 calibration rounds plus 90,000 confirmation rounds = 162,000.

Check the saved audit with:

```bat
python experiments/cifar10_cnn_confirmation_audit.py --check
```

Raw sources: [selected settings](results/cifar10_cnn_calibrated_v1/frozen_selection.json), [endpoints](results/cifar10_cnn_calibrated_v1/endpoint_summary.csv), [paired endpoints](results/cifar10_cnn_calibrated_v1/paired_endpoints.csv), [paired targets](results/cifar10_cnn_calibrated_v1/paired_targets.csv), [audit](results/cifar10_cnn_calibrated_v1/analysis_confirmation_audit.json).
