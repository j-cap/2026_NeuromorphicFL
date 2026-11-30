"""Rebuild M1/M3 manuscript products without training or result-file writes.

Retain all predeclared target products; add explicitly post-hoc ResNet checks
at 70/72/75% and document the historical supporting-audit protocols. --check
requires byte-identical derived products and unchanged frozen source inputs.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import build_calibrated_core as core
import build_three_architecture as three

REPO, PAPER = core.REPO, core.PAPER
FREEZE = PAPER/"evidence/review_m1_m3_freeze.json"
P11 = REPO/"experiments/results/p11_alignment_factorial"
P15 = REPO/"experiments/results/p15_operator_ablation"
TARGETS = (.70, .72, .75)


def file_hash(path):
    content = path.read_bytes()
    if path.suffix.lower() in {".py", ".csv", ".json", ".md", ".txt", ".tex", ".bib"}:
        content = content.replace(b"\r\n", b"\n")
    return hashlib.sha256(content).hexdigest()


def check_freeze():
    old, mlp = three.check_freeze()
    freeze = json.loads(FREEZE.read_text())
    assert freeze["status"] == "closed_existing_data_M1_M3_revision"
    assert freeze["new_training_or_selection"] is False
    for name, expected in freeze["files"].items():
        assert file_hash(REPO/name) == expected, "Frozen revision input changed: "+name
    return old, mlp, len(freeze["files"])


def scalar_keywords(node):
    result = {}
    for keyword in node.keywords:
        try:
            result[keyword.arg] = ast.literal_eval(keyword.value)
        except (ValueError, TypeError):
            pass  # The local_steps argument is the factorial study variable.
    return result


def audit_protocols():
    tree = ast.parse((REPO/"src/neuromorphicfl/final_baseline_campaign.py").read_text())
    config = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "FinalBaselineConfig")
    defaults = {n.target.id: ast.literal_eval(n.value) for n in config.body if isinstance(n, ast.AnnAssign)}
    tree = ast.parse((REPO/"experiments/p11_alignment_factorial.py").read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "experiment_config")
    call = next(n.value for n in ast.walk(function) if isinstance(n, ast.Return))
    alignment = {**defaults, **scalar_keywords(call)}
    assert (alignment["rounds"], alignment["threshold"], alignment["jump0"],
            alignment["jump_exponent"], alignment["init_scale"]) == (150, .025, .005, .1, .5)
    traces = core.read(P11/"combined_rounds.csv")
    summaries = [core.read(path)[0] for path in sorted(P11.glob("summary_*.csv"))]
    assert len(summaries) == 40 and len(traces) == 1240
    for row in summaries:
        assert int(row["audit_stride"]) == 5 and int(row["audited_rounds"]) == 31
        assert int(row["reference_per_client"]) == 6000
        curve = [r for r in traces if r["regime"] == row["regime"]
            and r["local_steps"] == row["local_steps"] and r["partition_seed"] == row["partition_seed"]]
        assert sorted(int(float(r["round"])) for r in curve) == [1]+list(range(5, 151, 5))
        assert all(int(float(r["reference_size"])) == 60000 for r in curve)
    selection = json.loads((P15/"selection.json").read_text())
    operator = selection["base_config"]
    assert (operator["rounds"], operator["threshold"], operator["jump0"],
            operator["jump_exponent"], operator["init_scale"]) == (120, .025, .005, .2, 1.)
    assert selection["configuration_frozen_before_heldout_evaluation"]
    assert len(selection["heldout_seeds"]) == 10 and selection["development_seed"] == 2400
    assert selection["selected"] == {"frozen": "frozen_full_persistent",
        "memoryless": "memoryless_t0p01", "subtractive": "subtractive_t0p025"}
    assert "log-traffic distance" in selection["selection_metric"]
    rows = []
    for regime in ("iid", "strong"):
        for steps in (1, 5):
            rows.append({"study": "alignment", "variant": regime+"_E"+str(steps),
                "dataset": "Fashion-MNIST", "architecture": "MLP", "rounds": 150,
                "local_steps": steps, "local_lr": alignment["local_lr"],
                "regularization": alignment["regularization"], "batch_size": alignment["batch_size"],
                "threshold": alignment["threshold"], "quantum0": alignment["jump0"],
                "quantum_exponent": alignment["jump_exponent"], "quantum_scale": alignment["jump_scale"],
                "leakage": alignment["rho"], "init_scale": alignment["init_scale"], "clients": 10,
                "seeds": 10, "checkpoint_stride": 5, "checkpoints_per_seed": 31,
                "reference_images_per_client": 6000, "development_seed": "",
                "selection_rule": "historical_frozen_setting_only_regime_and_local_steps_varied"})
    for variant, threshold in (("persistent_full", .025), ("memoryless_full", .01), ("persistent_subtractive", .025)):
        rows.append({"study": "operator", "variant": variant, "dataset": "CIFAR-10",
            "architecture": "compact_CNN", "rounds": 120, "local_steps": operator["local_steps"],
            "local_lr": operator["local_lr"], "regularization": operator["regularization"],
            "batch_size": operator["batch_size"], "threshold": threshold, "quantum0": operator["jump0"],
            "quantum_exponent": operator["jump_exponent"], "quantum_scale": operator["jump_scale"],
            "leakage": operator["rho"], "init_scale": operator["init_scale"], "clients": 10,
            "seeds": 10, "checkpoint_stride": "", "checkpoints_per_seed": "",
            "reference_images_per_client": "", "development_seed": selection["development_seed"],
            "selection_rule": selection["selection_metric"]})
    return rows


def late_targets():
    runs, curves, _ = core.load_panel("resnet14")
    assert runs["event"][0]["point_id"] == "event_t0p01_q0p0025"
    assert runs["stc"][0]["point_id"] == "stc_u1_d1_g4"
    assert runs["ef_topk"][0]["point_id"] == "ef_topk_p0p01_g4"
    targets, coverage = [], []
    for target in TARGETS:
        hits = {method: [next((r for r in curve if float(r["test_accuracy"]) >= target), None)
                        for curve in curves[method]] for method in core.METHODS}
        for method in core.METHODS:
            coverage.append({"analysis": "exploratory_post_hoc", "panel": "resnet14", "method": method,
                "target_percent": 100*target, "n_total": 10,
                "reached": sum(h is not None for h in hits[method]),
                "final_at_or_above": sum(float(r["final_test_accuracy"]) >= target for r in runs[method]),
                "missed_seeds": ";".join(str(r["partition_seed"]) for r, hit in zip(runs[method], hits[method]) if hit is None)})
            if method == "event":
                continue
            pairs = [(a, b) for a, b in zip(hits["event"], hits[method]) if a is not None and b is not None]
            estimate, low, high = three.paired([int(a["unicast_total_bits"]) for a, _ in pairs],
                [int(b["unicast_total_bits"]) for _, b in pairs], log=True) if pairs else (None, None, None)
            targets.append({"analysis": "exploratory_post_hoc", "panel": "resnet14", "reference": method,
                "target_percent": 100*target, "n_total": 10,
                "event_reached": sum(h is not None for h in hits["event"]),
                "reference_reached": sum(h is not None for h in hits[method]), "common_hits": len(pairs),
                "ratio": estimate, "ratio_ci95_low": low, "ratio_ci95_high": high,
                "saving_percent": 100*(1-estimate) if estimate is not None else None,
                "saving_ci95_low": 100*(1-high) if high is not None else None,
                "saving_ci95_high": 100*(1-low) if low is not None else None,
                "cost_wins": sum(int(a["unicast_total_bits"]) < int(b["unicast_total_bits"]) for a, b in pairs),
                "event_mean_first_saved_round": float(np.mean([int(a["round"]) for a, _ in pairs])) if pairs else None,
                "reference_mean_first_saved_round": float(np.mean([int(b["round"]) for _, b in pairs])) if pairs else None})
    return targets, coverage


def caption(source, text):
    start = source.index(r"\caption{")
    end, depth = start+len(r"\caption{"), 1
    while depth:
        depth += (source[end] == "{")-(source[end] == "}")
        end += 1
    return source[:start]+r"\caption{\qualityAuditRev{"+text+"}}"+source[end:]


def tables(targets):
    target = (PAPER/"generated/three_architecture_targets.tex").read_text()
    target = caption(target, r"Event's unicast saving: predeclared 50\% CIFAR-10 and 85\% Fashion-MNIST targets, followed by post-hoc ResNet checks. Descriptive 95\% intervals use paired log ratios; negative savings mean more traffic for Event.")
    rows = [r"\midrule", r"\multicolumn{3}{l}{\qualityAuditRev{\emph{Post-hoc ResNet checks versus STC}}} \\"]
    for level in (70, 72, 75):
        row = next(r for r in targets if r["reference"] == "stc" and r["target_percent"] == level)
        values = [f"ResNet, {level}\\%", "STC", f"{row['saving_percent']:.1f} [{row['saving_ci95_low']:.1f}, {row['saving_ci95_high']:.1f}]"]
        rows.append(" & ".join(r"\qualityAuditRev{"+x+"}" for x in values)+r" \\")
    pos = target.rindex(r"\bottomrule")
    target = target[:pos]+"\n".join(rows)+"\n"+target[pos:]
    target = target.replace(r"\end{tabular}", r"\end{tabular}"+"\n"+
        r"\par\smallskip\parbox{.98\columnwidth}{\footnotesize\qualityAuditRev{Predeclared rows and 70\%/72\% use ten pairs. At 75\%, Event/STC hits are 8/10 and 10/10; the comparison is conditional on eight common hits.}}")
    alignment = caption((PAPER/"generated/p11_alignment_table.tex").read_text(),
        r"Supporting Fashion-MNIST MLP alignment audit over 150 rounds. Thirty-one checkpoints (round 1 and every five rounds) are reconstructed in separate replays per seed. Values are mean $\pm$ sample SD across ten seed-level summaries. Settings are specified in Section~\ref{sec:experiments}.")
    operator = caption((PAPER/"generated/p15_operator_ablation_table.tex").read_text(),
        r"Traffic-matched 120-round compact-CIFAR operator audit. Thresholds are selected on a separate development partition as specified in Section~\ref{sec:experiments}. Values are mean $\pm$ sample SD across ten paired evaluation seeds.")
    operator = operator.replace(r"\begin{table}[t]", r"\begin{table}[!b]", 1)
    for text, name in ((alignment, "p11_alignment_table.tex"), (operator, "p15_operator_ablation_table.tex")):
        original = (PAPER/"generated"/name).read_text()
        # Captions and placement change; every original numeric cell is preserved.
        assert text[text.index(r"\begin{tabular"):text.index(r"\end{tabular")] == original[original.index(r"\begin{tabular"):original.index(r"\end{tabular")]
    return {"targets": target, "alignment_table": alignment, "operator_table": operator}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    counts = check_freeze()
    protocols = audit_protocols()
    targets, coverage = late_targets()
    output = {"evidence/review_m1_m3_"+name+".csv": core.csv_bytes(rows) for name, rows in (
        ("late_targets", targets), ("late_coverage", coverage), ("audit_protocols", protocols))}
    output.update({"generated/review_m1_m3_"+name+".tex":
        ("% Generated by build_quality_audit_revision.py; do not edit.\n"+text).encode()
        for name, text in tables(targets).items()})
    for name, content in output.items():
        path = PAPER/name
        if args.check:
            assert path.is_file() and path.read_bytes() == content, "Stale revision product: "+name
        else:
            path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(content)
    print(f"{'Validated' if args.check else 'Rebuilt'} {len(output)} M1/M3 products; 12 post-hoc contrasts; 7 audit cells; frozen inputs {counts}; no training.")


if __name__ == "__main__":
    main()
