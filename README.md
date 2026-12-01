# NeuromorphicFL

Research workspace for **neuromorphic federated learning via leaky integrate-and-fire (LIF) gradient communication**.

The central idea is to reinterpret communication-efficient distributed/federated optimization as an event-driven hybrid dynamical system. Local stochastic-gradient information is accumulated in LIF-like communication states. A client communicates only when accumulated evidence reaches a threshold, producing fixed signed parameter-update events whose timing/rate carries gradient-magnitude information.

## Repository structure

- `src/` — reusable objectives, optimizers, scalar and asynchronous simulation utilities, and metrics.
- `experiments/` — self-contained experiment scripts built on `src/` where appropriate.
- `report/` — evolving LaTeX knowledge base, bibliography, and figure conventions.
- `paper/ijcnn2027/` — submission plan and, once extracted, the concise IJCNN manuscript.

## Current experiment progression

1. **Stationary stochastic quadratic** — temporal evidence accumulation, event-rate encoding, wrong-sign probability, communication reduction, and leak.
2. **Large moving optimum** — tests externally changed objectives and exposes the communication–responsiveness trade-off.
3. **Moderate moving optimum** — controls the change-point state and shows that leak does not generically improve adaptation speed.
4. **Controlled stale membrane** — separates stale-sign erasure from useful threshold firing and identifies the LIF deadzone.
5. **Controlled asynchronous model drift** — keeps the local objective fixed while the server model moves, isolating the FL-specific source of gradient staleness.
6. **Two-client asynchronous learning** — a selected noisy operating point initially suggested a mild finite-memory advantage.
7. **Asynchrony × memory regime map** — shows that the same finite-memory optimum appears even at `R=1` and disappears in the zero-noise homogeneous control, so the robust explanation is stochastic evidence filtering / event regularization rather than a proven freshness benefit.
8. **Heterogeneous delayed gradients with compute-rate normalization** — introduces true in-flight stale gradients and different local optima. Genuine locally stale events can be observed under strong delays, but a fresh-gradient oracle shows that they are not the main source of IF degradation. LIF's larger gains come from suppressing heterogeneous event activity / creating a finite-memory deadzone, not from robust stale-gradient correction.

Two key negative results are now part of the project knowledge base:

- **reduced communication can be caused by silencing slow clients**, especially under wall-clock leakage;
- **finite LIF memory has not demonstrated a robust FL-specific stale-gradient advantage** in the scalar tests, even when true delayed gradients and heterogeneous local objectives are introduced.

The project has since consolidated the supported mechanism into Event-FedAvg:
conventional multi-step local model deltas drive persistent leaky evidence
states; sparse signed coordinate events update the server; and ordered replay
with checkpoint fallback provides complete bidirectional synchronization. The
matched-baseline campaign and theory tasks T1--T4 are complete. The P3
CIFAR-10 compact-CNN campaign also closes with a pass: Event-FedAvg remains on
the held-out communication--performance frontier. P4 has now extracted the
compact operator, encoder bounds, conditional optimization result, and
exact-gradient alignment audit into the manuscript. P5 has now frozen the
four-element visual argument: method schematic, cross-benchmark frontier,
compact headline table, and alignment-factorial table. P6--P9 are complete.
The subsequent P11 campaign crossed IID versus strong non-IID partitions with
$E=1$ versus $E=5$ over ten paired seeds and verified the exact pulse
decomposition on 1,240 audited snapshots. Its key directional effects hold for
every seed pair. The repository-verifiable P10 submission checks are complete.
The P12 headline extension has also rerun the eleven main-table and supporting
points over ten paired seeds. All seven newly added pairs preserve the reported
directions; the manuscript table and frontier now use the internally consistent
ten-seed campaign.
The remaining gates require the final author instructions, author approval,
submission-system PDF validation, and tagging the exact submitted commit.

## Publication planning

The gate-based plan for extracting the conference paper is maintained in
[`paper/ijcnn2027/PLAN.md`](paper/ijcnn2027/PLAN.md). It intentionally contains
no internal calendar dates: progress is controlled by scientific and
reproducibility gates.

GitHub Actions follow a two-tier execution policy: bounded paper/report checks
run automatically on pull requests, while all computational experiment
campaigns require explicit manual dispatch. The policy and resource controls
are documented in
[`.github/ACTIONS_POLICY.md`](.github/ACTIONS_POLICY.md).

The minimum clean-checkout commands and the explicit boundary between
artifact reproduction and full training reruns are documented in
[`paper/ijcnn2027/REPRODUCIBILITY.md`](paper/ijcnn2027/REPRODUCIBILITY.md).

The STC comparator extension is tracked in
[`experiments/STC_BASELINES_PLAN.md`](experiments/STC_BASELINES_PLAN.md).
Its first stage implements per-tensor sparse ternary compression, a real
Golomb/Rice wire codec, client/server residuals and native compressed downlink
accounting in the NumPy FedAvg runner. Run the bounded implementation checks
with `python experiments/stc_stage1.py verify`. Stage 2 provides the resumable
compact-CIFAR development campaign in
[`experiments/stc_cifar10_development.py`](experiments/stc_cifar10_development.py),
with its fixed grid and local commands documented in
[`experiments/STC_CIFAR10_DEVELOPMENT.md`](experiments/STC_CIFAR10_DEVELOPMENT.md).
The next experiment is the fixed 20-run compact-CIFAR confirmation in
[`experiments/stc_cifar10_confirmation.py`](experiments/stc_cifar10_confirmation.py).
Its primary/secondary roles, paired analysis and local commands are declared in
[`experiments/STC_CIFAR10_CONFIRMATION.md`](experiments/STC_CIFAR10_CONFIRMATION.md).
The result determines the scope of later benchmarks, PyTorch integration and
replacement publication evidence.

The completed ResNet baseline validation calibration is analyzed in
[`experiments/RESNET14_BASELINE_DEVELOPMENT_RESULTS.md`](experiments/RESNET14_BASELINE_DEVELOPMENT_RESULTS.md).
All 54 screens and nine continuations completed. The report preserves the
CE-selected primary settings and includes both sparse STC finalists, whose
communication/accuracy tradeoff challenges an overall Event advantage.
These validation results are separate from the completed ten-pair Event/Ström
test confirmation. The selected common-seed confirmation is documented in
[`experiments/RESNET14_CORE_CONFIRMATION.md`](experiments/RESNET14_CORE_CONFIRMATION.md):
thirty new Dense, EF-TopK and STC p=1/gain-4 fits reuse the twenty completed
pulse outcomes. This campaign includes no additional sparse-STC points or tuning.
All fifty outcomes are now complete and independently audited in
[`experiments/RESNET14_CORE_CONFIRMATION_RESULTS.md`](experiments/RESNET14_CORE_CONFIRMATION_RESULTS.md).
Event saves 23.4% of unicast traffic to 50% accuracy versus selected STC; final
quality/cost tradeoffs and the limits of a faster-convergence claim remain explicit.
Its [CPU codec acceleration](experiments/RESNET14_CODEC_SPEED.md) preserves exact
message bytes, native updates, predictions and communication accounting while
reducing the dominant STC serialization cost. Run commands stay the same.

The report in `report/main.tex` is intentionally more detailed than a paper draft. It is the project knowledge base from which the manuscript is distilled, and it records both successful mechanisms and falsified hypotheses.

## Common-budget CNN replacement

The fresh five-method CNN calibration and ten-seed confirmation are prepared in
[`experiments/CIFAR10_CNN_CALIBRATED.md`](experiments/CIFAR10_CNN_CALIBRATED.md).
All methods use one validation criterion, 18 screening configurations, and
three full-horizon continuations. Run calibration first, inspect the frozen
selection, then run all fifty fresh confirmation fits. The guide includes
parallel execution, resume, and result-commit commands.
