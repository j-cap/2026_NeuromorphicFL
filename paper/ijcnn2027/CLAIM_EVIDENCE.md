# Current manuscript claim-evidence map - 2026-11-30

The main evidence is the completed three-architecture matrix. Original two-CIFAR
and historical evidence remain intact and independently checked.

| Claim | Evidence | Scope |
|---|---|---|
| Stateful signed events and exact synchronization | Equations/algorithm, frozen runners and codecs, theory checker | Synchronous server host; partial participation is separately scoped |
| Bounded state and pathwise event budget | Main proposition and randomized algebra checks | No eventual-firing guarantee for weak evidence |
| Serialized event-upload upper bound | Explicit-index EVS1 candidate, 128-bit frames and padding | 135 P + (ceil(log2 d)+1) N; requests/synchronization excluded |
| Conditional finite-horizon gradient result (supplement only) | Preserved extended_analysis.tex, theorem and proof, original alignment diagnostics | Idealized smooth objective; alignment assumed and defect uncontrolled; no tested-network convergence claim |
| Fixed leakage/thresholding can leave nonstationary silent states | Explicit quadratic example in main paper; complete argument in supplement.tex | One-client, one-full-gradient-step special case; no quantitative claim about neural-network predictive error |
| Least final unicast cost in all three panels | three_architecture_endpoints.csv and endpoint_effects.csv, all 150 original run summaries | Ten paired wins against each reference at each frozen horizon; quality is separate |
| Lower cost to every declared CIFAR target | Preserved calibrated_core_targets.csv and new 36-contrast CSV | Only the two CIFAR panels; one compact Dense 55% miss remains censored |
| CIFAR 50% STC savings 57.8%/23.4% | Generated target table, original paired target summaries | Compact/ResNet; ten common hits and ten cost wins each |
| CIFAR 50% EF savings 95.8%/65.4% | Same target products | Cost to sampled accuracy, not universal faster convergence |
| Later-quality ResNet/STC cost savings unresolved | review_m1_m3_late_targets.csv | Explicitly post-hoc 70/72/75% checks; intervals span no saving; 75% Event/STC hits 8/10 versus 10/10 |
| Later-quality ResNet/EF traffic advantage conditional | Same late-target CSV and coverage table | 49.2% saving at 75% on eight common hits; EF reaches the target in all ten runs |
| ResNet Event/Ström quality/cost advantage | Paired +3.308 pp and 30.735% final saving | Residual encoder adapted to common FedAvg host |
| ResNet STC/EF final quality tradeoffs | Paired differences -0.724 pp [-1.611,0.163] and -0.943 [-1.575,-0.311] | No equivalence to STC or predictive superiority over EF |
| MLP final STC/Ström traffic savings 37.6%/14.5% | New endpoint effects, independent analysis_confirmation_effects.csv | All final paired accuracy intervals span zero; no equivalence |
| MLP 85% savings 17.6% vs STC, 10.0% more traffic vs Ström | New target CSV and original paired_targets.csv | Ten common pairs; Ström earlier/cheaper in nine |
| MLP 80% STC/Ström advantages unresolved | Paired target intervals span ratio one | Point estimates do not establish an advantage |
| MLP 87% ratios conditional and crossings transient | three_architecture_coverage.csv and target CSV | 7/9/6/8 common pairs versus Ström/STC/EF/Dense; only three Event final accuracies reach 87% |
| Dataset/model-specific calibration for every family | Immutable grids, protocols and selections | Equal bounded ResNet/MLP budgets; historical compact criteria differ |
| Competitive sparse STC development points exist | ResNet p=.05/gain4 and p=.01/gain4 study | Development only; selected quality points are not full frontiers |
| Persistence helps at a matched-traffic historical operating point | P15 ten-seed 120-round comparison and selection.json | Memoryless threshold .01 versus reference .025; full-reset accuracy advantage unresolved; no isolated leak benefit |
| Supporting audit units/protocols explicit | review_m1_m3_audit_protocols.csv, original source/defaults and 40 P11 summaries | Alignment protocol/table in standalone supplement: 150 rounds, 31 replayed checkpoints, ten seed-level summaries, full reference data; main operator audit: 120 rounds and traffic-matched thresholds |
| Final cost advantage under intermittent participation | calibrated_participation_endpoints.csv and endpoint_effects.csv, 150 original per-fit summaries | All ten final cost wins against each reference at all three fractions; conservative and operational unicast |
| Partial STC savings 9.4%/4.0%; Ström savings 5.5%/4.6% | Rebuilt paired log cost ratios, original analysis and independent audit | 20%/10% participation; exact returning-client and final synchronization charged |
| Partial accuracy differences versus compressed references unresolved | New paired endpoint effects and complete fifteen-row table | Event has highest mean accuracy; intervals span zero and do not establish equivalence |
| Target-cost and coverage exceptions under participation | All 36 new target contrasts and coverage/final-attainment CSV | 20% STC at 50% and Ström at 45% unresolved; 10%/55% hits 9/10/7/8/0; compressed common pairs 9/6/7 |
| Transfer of calibrated settings without partial retuning | Original protocol, confirmation freeze and new 719-file paper freeze | Compact-CNN historical calibration rules differ; no fraction-specific optimality or equal-compute cross-fraction claim |

build_three_architecture.py --check verifies both input freezes, reconstructs
all 150 endpoints and 36 first-crossing contrasts, and reconciles original
summaries, prior CIFAR products and the independent MLP audit. The claim checker
requires the Ström exception, censoring, quality and tuning qualifications in
the current manuscript. The old builder still checks its unchanged products.
build_calibrated_participation.py --check separately validates the participation
freeze, reconstructs the fifteen endpoints and all 36 target contrasts, and
reconciles original statistics against the independent audit. Historical P20
outputs remain archived and are no longer used in the manuscript narrative.
build_quality_audit_revision.py adds twelve explicitly exploratory late-quality
contrasts, coverage for all five methods, seven supporting-audit cells, and
revised captions preserving the historical tables' numeric bodies.
The M2 restructuring changes document placement, not those products. The theory
checker independently checks the encoder algebra and verifies the relocated
analysis/discussion against their reviewed checksums. Main-paper claims retain
the encoder/communication bounds; the conditional theorem and extended audit
are checked in their separate document.
