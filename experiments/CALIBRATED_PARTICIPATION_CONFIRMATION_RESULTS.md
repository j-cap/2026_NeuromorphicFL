# Calibrated participation confirmation: paper readiness

The completed panel is ready for paper integration and can be closed without
further training. Event has the highest mean final test accuracy and the lowest
mean final bidirectional unicast cost at all three participation levels. Its
final cost is lower in every paired comparison against every reference:
10/10 seeds x four references x three participation levels. Under partial
participation, the accuracy intervals versus the compressed references span
zero, so these results support a communication advantage with competitive
observed predictive performance, rather than established accuracy superiority
or equivalence.

Results source: research repository `j-cap/2026_NeuromorphicFL`, commit
`0961db52a760865dc1d922b7a146210cb9ef6702` ("Add ten-seed calibrated
participation confirmation"). All results are in
`experiments/results/calibrated_participation_v1/`. This report does not update
the manuscript; its historical P20 figure and paragraph still need replacement.

## Protocol and verification

There are 150 complete finite fits: five methods x three participation levels
x ten common seeds. Every fit uses the 20,570-parameter CIFAR-10 CNN, 50
registered clients, 1,800 rounds, five local SGD steps, batch size 32, local
learning rate 0.05 and L2 coefficient 0.0005. Each confirmation client has
1,000 training images, with 55% from its dominant class and 5% from each other
class. Partition seeds are 13100--14000 in steps of 100; SGD and selection
seeds add 100000 and 200000, respectively. The official test set has 10,000
images. Models are evaluated at round one and every 60 rounds, including the
fixed endpoint; the final result does not select the best test checkpoint.

All five configurations were calibrated for this dataset/model in the earlier
full-participation study and transferred unchanged. This experiment performs
no participation-specific tuning. Event uses threshold 0.05, initial quantum
0.01 and leak 0.999; Ström uses threshold 0.05 and native gain 0.1; STC retains
all coordinates before ternarization and uses gain 2; EF-TopK retains 5% and
uses gain 1; Dense uses gain `4*(1+r/100)^(-0.3)`. These are the compact-CNN
configurations, not the ResNet-selected gain-4 STC configuration. The historical
compact-CNN selection rules differed between families; this is not a new
common-budget optimization study or a claim of optimal tuning at each fraction.

The confirmation freeze records all fifteen development-pilot receipts,
fixed configurations and targets, and prohibits reuse of development
checkpoints. The gate checks protocol/completion, without an Event-win or
method-ranking requirement. Confirmation seeds are new; CIFAR-10 and its
official test set were already inspected during earlier project development.

The independent audit checks all 65 frozen source hashes, receipts and result
identities. It reproduces all seven original numerical CSV products in a
temporary copy and independently reconstructs catch-up from the schedules,
client synchronization cursors and actual recorded server-frame lengths:
270,000 round records and 4,650 saved evaluation fingerprints. It also rebuilds
all 72 paired endpoint effects and 36 paired target contrasts using Python
scalar arithmetic/statistics. All 712 pre-existing campaign files remain
unchanged; their normalized SHA-256 hashes are recorded in the audit JSON.

This verifies reported packet accounting and recorded reconstruction checks.
The model arrays and complete wire journals are not committed, so it does not
independently rerun model training or replay every packet numerically. No
dataset loading, training or new test evaluation is performed in this audit.
The ignored, local `latest_checkpoint_round` display field is excluded when
reproducing coverage; complete hashed receipts establish completion.

## Fixed-endpoint results

Accuracy is mean +/- sample SD over ten seeds. Costs are arithmetic means in
decimal Gbit after 1,800 rounds. Conservative total includes initial distribution,
uploads, selected-client requests, current downlink, actual returning-client
catch-up, and a hypothetical final exact synchronization of all 50 clients.
Operational total omits only that final synchronization.

| Participation | Method | Test accuracy [%] | Test CE | Conservative Gbit | Operational Gbit |
|---:|---|---:|---:|---:|---:|
| 100% | Event | **58.141 +/- 0.270** | **1.2275** | **1.9843** | **1.9843** |
| 100% | Ström | 57.334 +/- 0.461 | 1.2479 | 2.3107 | 2.3107 |
| 100% | STC | 56.694 +/- 0.811 | 1.3019 | 3.8227 | 3.8227 |
| 100% | EF-TopK | 56.852 +/- 0.751 | 1.2501 | 54.7912 | 54.7912 |
| 100% | Dense | 54.918 +/- 0.752 | 1.3885 | 118.5305 | 118.5305 |
| 20% | Event | **56.725 +/- 0.797** | 1.2642 | **2.0878** | **2.0829** |
| 20% | Ström | 56.483 +/- 0.718 | 1.2626 | 2.2084 | 2.2031 |
| 20% | STC | 56.063 +/- 0.904 | 1.3136 | 2.3039 | 2.2998 |
| 20% | EF-TopK | 56.192 +/- 0.608 | **1.2584** | 13.4777 | 13.4552 |
| 20% | Dense | 53.190 +/- 0.730 | 1.4065 | 33.2312 | 33.2048 |
| 10% | Event | **55.172 +/- 0.831** | 1.3045 | **1.9697** | **1.9588** |
| 10% | Ström | 54.794 +/- 1.402 | 1.3024 | 2.0656 | 2.0543 |
| 10% | STC | 53.951 +/- 1.749 | 1.3657 | 2.0517 | 2.0423 |
| 10% | EF-TopK | 54.904 +/- 1.054 | **1.2849** | 6.3529 | 6.3276 |
| 10% | Dense | 50.262 +/- 2.523 | 1.4662 | 17.2430 | 17.2134 |

Savings below use geometric means of per-seed Event/reference cost ratios,
with descriptive, unadjusted paired Student-t 95% intervals on log ratios.
They need not equal ratios of the arithmetic mean costs above. Accuracy effects
are paired Event-minus-reference percentage-point differences, with descriptive
unadjusted Student-t intervals.

| Participation | Reference | Final bit saving [%], 95% interval | Accuracy difference [pp], 95% interval |
|---:|---|---:|---:|
| 100% | Ström | 14.13 [13.08, 15.17] | +0.807 [0.427, 1.187] |
| 100% | STC | 48.10 [47.39, 48.80] | +1.447 [0.765, 2.129] |
| 100% | EF-TopK | 96.38 [96.34, 96.41] | +1.289 [0.702, 1.876] |
| 100% | Dense | 98.33 [98.30, 98.35] | +3.223 [2.661, 3.785] |
| 20% | Ström | 5.45 [4.54, 6.36] | +0.242 [-0.265, 0.749] |
| 20% | STC | 9.39 [8.57, 10.20] | +0.662 [-0.234, 1.558] |
| 20% | EF-TopK | 84.51 [84.37, 84.65] | +0.533 [-0.061, 1.127] |
| 20% | Dense | 93.72 [93.66, 93.78] | +3.535 [2.926, 4.144] |
| 10% | Ström | 4.63 [2.62, 6.59] | +0.378 [-0.536, 1.292] |
| 10% | STC | 4.02 [2.56, 5.45] | +1.221 [-0.181, 2.623] |
| 10% | EF-TopK | 69.00 [68.51, 69.48] | +0.268 [-0.480, 1.016] |
| 10% | Dense | 88.58 [88.40, 88.76] | +4.910 [2.995, 6.825] |

Event's final cost is lower for every seed against each reference, including
under operational accounting. The STC lead narrows substantially with partial
participation, to 9.4% and 4.0%. Positive mean accuracy differences versus the
compressed references under partial participation are not individually resolved
by these intervals. Intervals spanning zero do not establish equivalence or
noninferiority. Event's CE is slightly worse than EF-TopK and Ström in the
partial-participation means, so the method does not lead every predictive metric.

Worst-class accuracy also warrants a precise description. At 20% participation,
the means are Event 29.75%, Ström 28.40%, STC 30.54%, EF-TopK 32.84% and Dense
30.64%. At 10% they are Event 27.76%, Ström 24.02%, STC 23.97%, EF-TopK 28.17%
and Dense 23.28%. The exploratory paired intervals for Event minus Ström and STC
at 10% are +3.74 [0.29, 7.19] pp and +3.79 [0.39, 7.19] pp. These are additional
descriptive checks, not multiplicity-adjusted confirmatory claims. The pilot's
10% average-accuracy shortfall does not persist in the ten-seed final means;
this does not establish uniform class-level or per-seed dominance.

## Accuracy targets and censoring

Use 50% as the clearest common target: all five methods reach it in all ten
seeds at all three fractions. The protocol also fixes 45% and 55%, which must
remain reported in the artifact. Targets are each run's first saved crossing,
with no interpolation or stability requirement. They can be transient.

| Participation | Reference | Event bit saving at 50% accuracy [%], 95% interval | Common hits |
|---:|---|---:|---:|
| 100% | Ström | 30.69 [24.86, 36.06] | 10/10 |
| 100% | STC | 59.64 [56.13, 62.87] | 10/10 |
| 100% | EF-TopK | 97.95 [97.75, 98.13] | 10/10 |
| 100% | Dense | 99.23 [99.15, 99.30] | 10/10 |
| 20% | Ström | 18.61 [5.53, 29.88] | 10/10 |
| 20% | STC | 16.60 [-5.05, 33.78] | 10/10 |
| 20% | EF-TopK | 88.56 [87.09, 89.85] | 10/10 |
| 20% | Dense | 96.65 [96.02, 97.17] | 10/10 |
| 10% | Ström | 23.85 [10.04, 35.54] | 10/10 |
| 10% | STC | 26.21 [17.83, 33.74] | 10/10 |
| 10% | EF-TopK | 78.47 [75.09, 81.40] | 10/10 |
| 10% | Dense | 95.35 [94.54, 96.05] | 10/10 |

Across the 36 target/reference/fraction contrasts, 34 have at least one common
hit; all 34 point estimates favor Event. Thirty-two descriptive intervals are
entirely below a cost ratio of one. Two remain unresolved: 20% participation
versus Ström at the 45% target (11.75% saving, interval [-1.23, 23.06]) and
versus STC at the 50% target (16.60%, [-5.05, 33.78]). Dense never reaches 55%
under either partial fraction; its two ratios remain missing, not zero.

At 55% accuracy, the number of seeds that ever cross the target is:

| Participation | Event | Ström | STC | EF-TopK | Dense |
|---:|---:|---:|---:|---:|---:|
| 100% | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 |
| 20% | 10/10 | 10/10 | 10/10 | 10/10 | 0/10 |
| 10% | 9/10 | 10/10 | 7/10 | 8/10 | 0/10 |

The 10% Event/Ström, Event/STC and Event/EF-TopK 55%-target cost ratios are
conditional on 9, 6 and 7 common-hit pairs, respectively. Event misses this
target on partition seed 13800; STC misses 13200, 13400 and 13700; EF-TopK
misses 13400 and 13600. At the final 10% endpoint, only 7 Event, 5 Ström,
3 STC and 6 EF-TopK runs remain at or above 55%. Thus a lower conditional
crossing cost does not imply better target reliability or stable attainment.
STC also often crosses earlier in communication rounds, especially under full
participation. The paper should claim communication efficiency, not a general
faster-convergence result.

## What the accounting explains

At 20% participation, Event's mean final cost consists of 0.0701 Gbit update
uploads, 0.0006 Gbit selected requests, 0.3974 Gbit current downlink,
1.5819 Gbit returning-client catch-up, 0.0329 Gbit initialization and
0.0049 Gbit final catch-up. At 10%, the corresponding costs are 0.0579,
0.0003, 0.1958, 1.6719, 0.0329 and 0.0109 Gbit. Final catch-up includes its
requests. The average per-run returning-client catch-up share is 75.77% and
84.88%, respectively. This explains why savings versus other compressed
methods narrow even though Event retains a large advantage versus Dense.
The advantage is not created by omitting stale-client synchronization or by
counting one broadcast copy instead of separate recipient deliveries.

Operational savings versus STC remain 9.44% at 20% and 4.11% at 10%; versus
Ström they remain 5.45% and 4.64%. The final synchronization convention changes
the magnitude slightly, without changing the final ranking.

These are serialized-payload unicast costs, not measured network time, energy,
transport overhead or storage. At full participation, total cost matches the
existing hosts' convention. This new study assigns requests to the physical
uplink; older tables group them into synchronization/control, so direction
breakdowns need a consistent label before combining them.

Fixed 1,800-round runs involve 450,000, 90,000 and 45,000 local SGD steps per
fit at 100%, 20% and 10% participation. Methods are compute-matched within a
fraction. Cross-fraction comparisons are not equal-compute experiments, and
the inclusion weights act before each method's native nonlinear operator.

## Manuscript integration decision

Replace the historical three-method P20 figure and paragraph with this
five-method, ten-seed, frozen-setting robustness extension. Keep the 50/50
control distinct from the earlier ten-client core panel. The original
`confirmation_comparison.pdf` and its existing generator
`calibrated_participation_analysis.py` provide the verified six-panel research
plot. For the paper, select a legible layout emphasizing the two partial
fractions; retain all methods and fractions in the supplementary artifact.
Captions must distinguish sample-SD bands from the paired effect intervals.

A suitable central statement is: "With 50 registered clients and calibrated
configurations transferred without retuning, Event retains the lowest final
unicast traffic at both partial-participation levels and the highest mean test
accuracy. Relative to STC, final traffic falls by 9.4% at 20% participation
and 4.0% at 10%, including returning-client and final synchronization costs.
Paired accuracy intervals versus the compressed baselines span zero."

Update the existing limitation that the new five-method ranking is untested
under partial participation. Retain the limitations on transferred settings,
target censoring, fixed-round compute and serialized-payload accounting.
No further training is needed to make this agreed panel ready for integration.

## Reproducing this analysis

The following command is read-only and checks the committed independent
derivatives, without downloading data or running training:

```bat
python experiments/calibrated_participation_confirmation_audit.py --check
```

To regenerate the independent derivatives, including the required result commit:

```bat
python experiments/calibrated_participation_confirmation_audit.py
git add experiments/results/calibrated_participation_v1/analysis_confirmation_independent_*
git diff --cached --check
git commit -m "Rebuild independent participation confirmation audit"
git push origin main
```

The audit JSON closes this panel's original input inventory. New audit products
do not modify the frozen training sources or the existing full-panel evidence.
