# Fresh CIFAR-10 CNN calibration and paired confirmation

Research repository: **2026_NeuromorphicFL**. Manuscript repository:
**2026_NeuromorphicFL_Paper**.

This campaign repeats all five methods with one development split, validation
criterion, budget, and promotion rule. All candidate and confirmation fits
are new. Output: `experiments/results/cifar10_cnn_calibrated_v1/`.
Existing CNN/participation results remain historical until replacement evidence
has been analysed; the completed ResNet and MLP results remain frozen.

## 1. Run calibration first

Use the existing environment in Windows Command Prompt:

```bat
cd /d C:\Users\WeberJ\2026_NeuromorphicFL
conda activate neuromorphicfl-resnet14
git pull --ff-only
python experiments/cifar10_cnn_calibrated.py verify
python experiments/cifar10_cnn_calibrated.py preflight --workers auto
python experiments/cifar10_cnn_calibrated.py tune --workers auto

git add experiments/results/cifar10_cnn_calibrated_v1
git commit -m "Add common-budget CIFAR10 CNN validation calibration"
git push origin main
```

This trains 90 screening candidates, continues up to 15 finalists, and freezes
five selections using validation CE. It stops before the official test batch
is opened. Send these results for validation-only analysis before confirmation.

## 2. Run ten paired confirmation seeds

After inspecting the frozen validation choices:

```bat
cd /d C:\Users\WeberJ\2026_NeuromorphicFL
conda activate neuromorphicfl-resnet14
git pull --ff-only
python experiments/cifar10_cnn_calibrated.py confirm --workers auto

git add experiments/results/cifar10_cnn_calibrated_v1
git commit -m "Add fresh CIFAR10 CNN ten-seed five-method confirmation"
git push origin main
```

The selection is independently reconstructed before test arrays are opened.
All fifty method/seed combinations start from initialization on the full
training set; confirmation also generates saved-result analysis.
For unattended calibration followed immediately by confirmation:

```bat
python experiments/cifar10_cnn_calibrated.py run --workers auto
git add experiments/results/cifar10_cnn_calibrated_v1
git commit -m "Add common-budget CIFAR10 CNN calibration and confirmation"
git push origin main
```

Use one coordinator. Repeating the same command resumes checkpoints and skips
finished receipts. Worker count can change on resume. Ctrl+C requests a stop
at the next saved checkpoint; keep the terminal open until workers finish.
Monitor from another terminal with:

```bat
python experiments/cifar10_cnn_calibrated.py status
```

## Scientific protocol

| Item | Fixed choice |
|---|---|
| Dataset/model | CIFAR-10; original ReLU CNN, 20,570 parameters |
| Federation | Ten synchronous, equally weighted clients, full participation |
| Class allocation | 55% dominant class; 5% each other class |
| Local training | Five SGD steps/round, batch 32, learning rate 0.05, L2 coefficient 0.0005 |
| Initialization | Original CNN initialization, seed 7777, scale one, identical across methods |
| Development data | 45,000 training / 5,000 validation; 4,500 training examples/client |
| Development seeds | Partition 15000; validation split 25000; SGD 105000 |
| Screening | 18 configurations per method, all to 600 rounds |
| Continuation | Best three per method continue from exact checkpoints to round 1,800 |
| Promotion/selection | Lowest validation CE, then total unicast bits, then configuration identifier |
| Calibration budget | At most 14,400 unique rounds/method; 72,000 over five methods |
| Confirmation | Ten partition seeds 15100–16000, step 100; SGD seeds 105100–106000 |
| Confirmation data | Full 50,000 training images, 5,000/client; official 10,000-image test set |
| Confirmation budget | Five methods × ten seeds × 1,800 rounds = 90,000 rounds |
| Predictive endpoints | Fixed-round test accuracy and unregularized test CE |
| Evaluation | Round one and every 60 rounds; fixed batches of 512, one forward pass |
| Accuracy targets | 45%, 50%, 55%; first saved per-run crossing, possibly transient |
| Primary communication | Actual encoded bidirectional unicast, recipient copies, initialization, metadata, padding, round requests |
| Paired summaries | Geometric mean cost ratios; descriptive 95% Student-t intervals on log ratios, transformed back |

Each continuation retains model, encoder/residual, RNG, traffic, and evaluation
state. Confirmation has a different identity and checkpoint. Numerical failures
remain recorded, without replacement candidates, seeds, or an enlarged grid.
Incomplete confirmation blocks paired-effect reporting.

This follows the MLP's single-screen/top-three design at the CIFAR horizons.
Historical ResNet pulse studies reached the same 18-screen/three-continuation
allowance through 15 initial candidates plus a three-candidate extension;
its other three methods used one 18-candidate screen. These different historical
promotion paths remain documented. Equal budgets do not guarantee global
hyperparameter optimality.

## Fixed grids: 18 configurations each

| Method | Grid |
|---|---|
| Event | Threshold {0.0125, 0.025, 0.05} × initial quantum {0.0025, 0.005, 0.01} × decay exponent {0.1, 0.2}; leak 0.999, persistent full-reset memory, gain one |
| Ström-style | Threshold {0.0025, 0.005, 0.01, 0.025, 0.05, 0.1} × native gain {0.05, 0.1, 0.5}; nonleaky subtractive residual |
| FedAvg | Initial server gain {0.25, 0.5, 1, 1.5, 2, 4} × decay exponent {0, 0.1, 0.3} |
| STC | Symmetric per-tensor upload/download retention {0.01, 0.05, 0.25, 1} × gain {0.5, 1, 2, 4}; plus upload 0.01 or 0.25 / download 1 / gain 1 |
| EF-TopK | Global retained fraction {0.01, 0.025, 0.05, 0.1} × gain {0.5, 1, 2, 4}; plus retained fraction 0.005 or 0.25 / gain 1 |

The schedule scale is 100. Ström's native gain equals learning rate times the
FedAvg-equivalent gain: {0.05, 0.1, 0.5} corresponds to {1, 2, 10}.
STC retention one still ternarizes and retains both error-feedback residuals.
EF-TopK retains float32 values, global support, and its client residual.

The grids include the historical CNN operating points. Those earlier outcomes
informed this subsequent study: fresh calibration and seeds do not constitute
an untouched dataset. The test batch is included in the CIFAR archive but is
not parsed, hashed, or evaluated during calibration.

## Execution and verification

Independent configurations and seed fits run in Windows-compatible spawned
processes, with client order fixed within each fit. `--workers auto` uses half
the logical CPUs, capped at 12, with one BLAS thread per worker. An explicit
count such as `--workers 8` is supported. Read-only raw uint8 image memory maps
are shared. Normalization remains inside the original CNN forward function.
Existing byte-equivalent accelerated message encoders are reused.
Checkpoints are saved every 60 rounds and at a requested stage boundary.

`verify` uses synthetic raw images only. It checks native model/residual parity
for all five methods, exact resume, one-/multiple-process equivalence, allocation
coverage, test-access gating, validation-only selection, receipt integrity,
and independent communication/target accounting. It provides no predictive
evidence. The source/runtime/data contract is immutable; training resume
requires the original numerical runtime. Saved-result analysis needs no data
cache or model checkpoints.

Calibration outputs include `screen_summary.csv`, `finalist_summary.csv`,
`promotion.json`, `frozen_selection.json`, and `selected.csv`. Confirmation adds
`confirmation_completion.json`, `confirmation_runs.csv`, `confirmation_history.csv`,
`endpoint_summary.csv`, `paired_endpoints.csv`, `target_crossings.csv`,
`paired_targets.csv`, and `comparison.pdf`/`comparison.png`.

Rebuild saved-result analysis with:

```bat
python experiments/cifar10_cnn_calibrated.py analyze
git add experiments/results/cifar10_cnn_calibrated_v1
git commit -m "Update calibrated CIFAR10 CNN analysis"
git push origin main
```

Checkpoints, raw data, progress files, claims, and locks remain local. Tracked
evidence consists of root-level CSV/JSON records and final plots.
