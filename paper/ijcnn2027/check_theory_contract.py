"""Executable checks for the compact Event-FedAvg theory contract.

This is not a proof assistant. It independently exercises the algebraic
identities used in the paper and guards the correspondence between the paper's
transition and the frozen implementation against accidental drift.
"""

from __future__ import annotations

import math
import hashlib
import json
from pathlib import Path
import random


REPO = Path(__file__).resolve().parents[2]
IMPLEMENTATION = REPO / "src" / "neuromorphicfl" / "final_baseline_campaign.py"
PAPER = REPO / "paper" / "ijcnn2027" / "main.tex"
SUPPLEMENT = PAPER.with_name("supplement.tex")


def check_scalar_encoder() -> None:
    rng = random.Random(20260904)
    for _ in range(500):
        threshold = rng.uniform(0.05, 2.0)
        state = rng.uniform(-0.999 * threshold, 0.999 * threshold)
        initial = state
        event_count = 0
        total_input = 0.0
        for _round in range(200):
            rho = rng.random()
            evidence = rng.gauss(0.0, 0.4)
            total_input += abs(evidence)
            pretrigger = rho * state + evidence
            fired = abs(pretrigger) >= threshold
            event_count += int(fired)
            state = 0.0 if fired else pretrigger
            assert abs(state) < threshold
        assert event_count * threshold <= abs(initial) + total_input + 1e-12


def check_alignment_and_energy() -> None:
    rng = random.Random(20260905)
    for _ in range(500):
        clients = rng.randint(1, 12)
        dimension = rng.randint(1, 40)
        gradient = [rng.uniform(-2.0, 2.0) for _ in range(dimension)]
        pulses = [
            [rng.choice((-1, 0, 0, 0, 1)) for _ in range(dimension)]
            for _ in range(clients)
        ]
        aggregate = [sum(pulse[j] for pulse in pulses) for j in range(dimension)]
        event_count = sum(value * value for pulse in pulses for value in pulse)
        descent = sum(
            abs(gradient[j])
            for pulse in pulses
            for j, value in enumerate(pulse)
            if value * gradient[j] < 0.0
        )
        harmful = sum(
            abs(gradient[j])
            for pulse in pulses
            for j, value in enumerate(pulse)
            if value * gradient[j] > 0.0
        )
        inner = -sum(g * c for g, c in zip(gradient, aggregate))
        assert math.isclose(inner, descent - harmful, rel_tol=1e-12, abs_tol=1e-12)
        energy = sum(value * value for value in aggregate)
        assert energy <= clients * event_count


def check_alignment_decomposition() -> None:
    rng = random.Random(20260906)
    for _ in range(500):
        clients = rng.randint(1, 12)
        dimension = rng.randint(1, 40)
        weights = [rng.random() for _ in range(clients)]
        total_weight = sum(weights)
        weights = [weight / total_weight for weight in weights]
        local_gradients = [
            [rng.uniform(-2.0, 2.0) for _ in range(dimension)]
            for _ in range(clients)
        ]
        proxies = [
            [rng.uniform(-2.0, 2.0) for _ in range(dimension)]
            for _ in range(clients)
        ]
        pulses = [
            [rng.choice((-1, 0, 0, 1)) for _ in range(dimension)]
            for _ in range(clients)
        ]
        gradient = [
            sum(weights[i] * local_gradients[i][j] for i in range(clients))
            for j in range(dimension)
        ]
        aggregate = [sum(pulses[i][j] for i in range(clients)) for j in range(dimension)]
        alignment = -sum(gradient[j] * aggregate[j] for j in range(dimension))
        ideal = 0.0
        memory = 0.0
        drift = 0.0
        heterogeneity = 0.0
        for i in range(clients):
            for j in range(dimension):
                sign = pulses[i][j]
                if sign == 0:
                    continue
                proxy = proxies[i][j]
                local_gradient = local_gradients[i][j]
                ideal += abs(proxy)
                if sign * proxy < 0.0:
                    memory += 2.0 * abs(proxy)
                drift += (-local_gradient - proxy) * sign
                heterogeneity += (local_gradient - gradient[j]) * sign
        assert math.isclose(
            alignment,
            ideal - memory + drift + heterogeneity,
            rel_tol=1e-11,
            abs_tol=1e-11,
        )


def check_implementation_correspondence() -> None:
    source = IMPLEMENTATION.read_text(encoding="utf-8")
    required = (
        "evidence_gain = 1.0 / config.local_lr",
        "event_state *= config.rho",
        "event_state[client] += evidence_gain * float(weights[client]) * deltas[client]",
        "mask = np.abs(event_state[client]) >= config.threshold",
        "signs = np.sign(event_state[client, mask]).astype(np.int8)",
        "aggregate[mask] += jump * signs.astype(np.float32)",
        "event_state[client, mask] = 0.0",
    )
    missing = [snippet for snippet in required if snippet not in source]
    if missing:
        raise AssertionError(f"implementation/theory correspondence drift: {missing}")

    paper = PAPER.read_text(encoding="utf-8")
    paper_requirements = (
        "\\vect{a}_i^r=\\frac{p_i}{\\eta_r}\\vect{\\delta}_i^r",
        "\\vect{C}^r=\\sum_{i=1}^M\\vect{c}_i^r",
        "\\vect{w}^{r+1}=\\vect{w}^r+q_r\\vect{C}^r",
        "N_R^{\\rm coord}\\leq",
        "U_R\\leq135P_R",
        "\\label{eq:silent-state}",
        "Supplementary Analysis",
    )
    absent = [snippet for snippet in paper_requirements if snippet not in paper]
    if absent:
        raise AssertionError(f"paper theory contract drift: {absent}")

    # The complete reviewed argument is retained in a separate document.
    # Only its results cross-reference and trailing blank lines are normalized.
    contract = json.loads((PAPER.parent / "evidence/analysis_supplement_contract.json").read_text())
    extended = (PAPER.parent / "supplementary/extended_analysis.tex").read_text()
    original = extended
    for old, new in contract["relocation_substitutions"].items():
        original = original.replace(new, old)
    original = original.rstrip("\n") + "\n" * contract["analysis_trailing_lf_count"]
    assert hashlib.sha256(original.encode()).hexdigest() == contract["original_analysis_body_sha256"]
    audit = (PAPER.parent / "supplementary/alignment_audit.tex").read_text(encoding="utf-8")
    audit = audit.rstrip("\n") + "\n" * contract["audit_trailing_lf_count"]
    assert hashlib.sha256(audit.encode()).hexdigest() == contract["alignment_discussion_sha256"]
    for fragment in ("A_r=P_r-R_r+L_r+B_r", "\\E[A_r\\mid\\mathcal{F}_r]",
                     "This normalized trajectory ratio compares realized first-order descent",
                     "Since the theorem does not bound", "\\label{eq:stationarity}"):
        assert fragment in extended, ("missing relocated analysis", fragment)
    for fragment in ("\\begin{theorem}", "\\label{eq:stationarity}",
                     "\\input{generated/review_m1_m3_alignment_table}"):
        assert fragment not in paper, ("extended analysis returned to main paper", fragment)
    supplement = " ".join(SUPPLEMENT.read_text().split())
    for fragment in ("expected aggregate alignment is not proved", "ReLU",
                     "global smoothness", "not a convergence guarantee",
                     "\\input{supplementary/extended_analysis}",
                     "\\input{supplementary/alignment_audit}"):
        assert fragment in supplement, ("missing supplement scope", fragment)


def main() -> None:
    check_scalar_encoder()
    check_alignment_and_energy()
    check_alignment_decomposition()
    check_implementation_correspondence()
    print("Event-FedAvg theory contract checks passed")


if __name__ == "__main__":
    main()
