"""Rebuild the closed 50-client participation study from committed evidence.

No training, image loading or experiment writes. Validate the separate input
freeze, rebuild endpoints/paired contrasts/target coverage from per-fit files,
and reconcile with both the original analysis and the independent audit.
--check requires byte-identical paper products.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import build_calibrated_core as common
from build_three_architecture import paired
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

REPO, PAPER = common.REPO, common.PAPER
ROOT = REPO / "experiments/results/calibrated_participation_v1"
FREEZE = PAPER / "evidence/calibrated_participation_freeze.json"
SEEDS = tuple(range(13100, 14100, 100))
ACTIVE, TARGETS, METHODS = (50, 10, 5), (.45, .50, .55), common.METHODS


def file_hash(path):
    content = path.read_bytes()
    if path.suffix.lower() in {".py", ".csv", ".json", ".md", ".txt", ".tex", ".bib"}:
        content = content.replace(b"\r\n", b"\n")
    return hashlib.sha256(content).hexdigest()


def check_freeze():
    freeze = json.loads(FREEZE.read_text())
    assert freeze["status"] == "closed_calibrated_participation_panel"
    for name, expected in freeze["files"].items():
        assert file_hash(REPO/name) == expected, ("Participation input changed", name)
    audit = json.loads((ROOT/"analysis_confirmation_independent_audit.json").read_text())
    protocol = json.loads((ROOT/"protocol.json").read_text())
    assert audit["status"] == "closed_confirmation_protocol_accounting_and_statistics_verified"
    assert (audit["complete_fits"], audit["raw_round_records"], audit["sampled_fingerprints"]) == (150, 270000, 4650)
    assert audit["source_hashes_verified"] == 65 and audit["all_original_files_unchanged"]
    assert audit["contract_sha256"] == freeze["contract_sha256"]
    assert protocol["protocol"]["fixed_settings"] == "full_participation_selected_points_transferred_without_retuning"
    omitted = freeze.get("omitted_artifact_extras", {})
    if omitted:
        assert freeze.get("artifact_profile") == "anonymous_output_reproduction"
        assert all(name.startswith("experiments/results/calibrated_participation_v1/")
                   and name.endswith("_rounds.csv") for name in omitted)
    for name, expected in audit["original_files_sha256"].items():
        relative = (ROOT/name).relative_to(REPO).as_posix()
        if relative in omitted:
            assert omitted[relative] == expected
        else:
            assert file_hash(ROOT/name) == expected, name
    return freeze


def load():
    runs, curves, hits = {}, {}, {}
    for active in ACTIVE:
        for method in METHODS:
            rows, histories = [], []
            for seed in SEEDS:
                stem = f"confirmation_k{active:02d}_{method}_p{seed}"
                receipt = json.loads((ROOT/(stem+"_receipt.json")).read_text())
                assert receipt["state"] == "complete"
                for kind in ("summary", "history"):
                    assert file_hash(ROOT/(stem+"_"+kind+".csv")) == receipt["sha256"][kind]
                row = common.read(ROOT/(stem+"_summary.csv"))[0]
                curve = common.read(ROOT/(stem+"_history.csv"))
                assert (int(row["active_clients"]), row["method"], int(row["partition_seed"]), int(row["rounds"])) == (active, method, seed, 1800)
                assert (int(row["train_seed"]), int(row["selection_seed"])) == (seed+100000, seed+200000)
                assert row["evaluation_scope"] == "test" and int(row["terminal_verified_clients"]) == 50
                assert int(row["local_sgd_steps"]) == 1800*active*5
                assert [int(r["round"]) for r in curve] == [1]+list(range(60, 1801, 60))
                assert curve[-1]["model_sha256"] == row["model_sha256"]
                for r in curve:
                    assert int(r["unicast_total_bits"]) == int(r["uplink_bits"])+int(r["unicast_downlink_bits"])
                    assert int(r["unicast_total_bits"]) == int(r["operational_total_bits"])+int(r["terminal_catchup_bits"])
                # Terminal cost is hypothetical if stopping at each saved round;
                # it is never repeatedly added to operational training traffic.
                assert np.all(np.diff([int(r["operational_total_bits"]) for r in curve]) >= 0)
                rows.append(row); histories.append(curve)
                for target in TARGETS:
                    hits[active, method, seed, target] = next((r for r in curve if float(r["test_accuracy"]) >= target), None)
            runs[active, method], curves[active, method] = rows, histories
    return runs, curves, hits


def numerical_products(runs, curves, hits):
    endpoints, effects, targets, coverage, history = [], [], [], [], []
    for active in ACTIVE:
        for method in METHODS:
            rows = runs[active, method]
            point = {"active_clients": active, "method": method, "n": 10, "rounds": 1800}
            for field in ("final_test_accuracy", "final_test_ce", "final_test_worst_class_accuracy",
                "unicast_total_bits", "operational_total_bits", "uplink_bits", "unicast_downlink_bits",
                "initial_sync_bits", "cumulative_update_uplink_bits", "cumulative_request_bits",
                "cumulative_current_downlink_bits", "cumulative_catchup_replay_bits",
                "cumulative_catchup_checkpoint_bits", "terminal_catchup_bits", "local_sgd_steps"):
                values = np.array([float(row[field]) for row in rows])
                point[field+"_mean"], point[field+"_std"] = float(values.mean()), float(values.std(ddof=1))
            endpoints.append(point)
            x = np.array([[int(row["unicast_total_bits"])/1e9 for row in c] for c in curves[active, method]])
            y = np.array([[100*float(row["test_accuracy"]) for row in c] for c in curves[active, method]])
            for j, rnd in enumerate([1]+list(range(60, 1801, 60))):
                history.append({"active_clients": active, "method": method, "round": rnd,
                    "mean_unicast_Gbit": float(x[:, j].mean()), "mean_accuracy_percent": float(y[:, j].mean()),
                    "sd_accuracy_percent": float(y[:, j].std(ddof=1))})
            for target in TARGETS:
                reached = [hits[active, method, seed, target] for seed in SEEDS]
                coverage.append({"active_clients": active, "method": method, "target_accuracy": target,
                    "reached": sum(r is not None for r in reached), "n_total": 10,
                    "final_at_or_above": sum(float(row["final_test_accuracy"]) >= target for row in rows),
                    "missed_seeds": ";".join(str(seed) for seed, hit in zip(SEEDS, reached) if hit is None)})
            if method == "event":
                continue
            event = runs[active, "event"]
            for metric, field, scale, log in (
                ("accuracy_difference_pp", "final_test_accuracy", 100, False),
                ("ce_difference", "final_test_ce", 1, False),
                ("unicast_ratio", "unicast_total_bits", 1, True),
                ("operational_ratio", "operational_total_bits", 1, True),
                ("uplink_ratio", "uplink_bits", 1, True),
                ("downlink_ratio", "unicast_downlink_bits", 1, True)):
                a = [scale*float(row[field]) for row in event]
                b = [scale*float(row[field]) for row in rows]
                estimate, low, high = paired(a, b, log=log)
                effects.append({"active_clients": active, "reference": method, "metric": metric, "n": 10,
                    "estimate": estimate, "ci95_low": low, "ci95_high": high,
                    "event_fewer_bits": sum(u < v for u, v in zip(a, b)) if log else None,
                    "saving_percent": 100*(1-estimate) if log else None,
                    "saving_ci95_low": 100*(1-high) if log else None,
                    "saving_ci95_high": 100*(1-low) if log else None})
            for target in TARGETS:
                pairs = [(hits[active, "event", seed, target], hits[active, method, seed, target]) for seed in SEEDS]
                common_hits = [(a, b) for a, b in pairs if a is not None and b is not None]
                estimate, low, high = paired([int(a["unicast_total_bits"]) for a, _ in common_hits],
                    [int(b["unicast_total_bits"]) for _, b in common_hits], log=True) if common_hits else (None, None, None)
                targets.append({"active_clients": active, "reference": method, "target_accuracy": target,
                    "event_reached": sum(a is not None for a, _ in pairs),
                    "reference_reached": sum(b is not None for _, b in pairs), "common_hits": len(common_hits),
                    "estimate": estimate, "ci95_low": low, "ci95_high": high,
                    "saving_percent": 100*(1-estimate) if estimate is not None else None,
                    "saving_ci95_low": 100*(1-high) if high is not None else None,
                    "saving_ci95_high": 100*(1-low) if low is not None else None,
                    "event_fewer_bits": sum(int(a["unicast_total_bits"]) < int(b["unicast_total_bits"]) for a, b in common_hits),
                    "earlier": sum(int(a["round"]) < int(b["round"]) for a, b in common_hits),
                    "same_sampled_round": sum(a["round"] == b["round"] for a, b in common_hits),
                    "later": sum(int(a["round"]) > int(b["round"]) for a, b in common_hits)})
    return {"endpoints": endpoints, "endpoint_effects": effects, "targets": targets,
            "coverage": coverage, "history": history}


def reconcile(products):
    for row in common.read(ROOT/"confirmation_endpoint_summary.csv"):
        point = next(r for r in products["endpoints"] if r["active_clients"] == int(row["active_clients"]) and r["method"] == row["method"])
        assert int(row["complete"]) == 10 and int(row["numerical_failure"]) == int(row["pending"]) == 0
        for key, value in point.items():
            if key.endswith(("_mean", "_std")) and key in row:
                assert np.isclose(value, float(row[key]), rtol=1e-10, atol=1e-10), key
    for rows, sources in ((products["endpoint_effects"], ("confirmation_paired_endpoints.csv", "analysis_confirmation_independent_effects.csv")),
                          (products["targets"], ("confirmation_paired_targets.csv", "analysis_confirmation_independent_targets.csv"))):
        for source in sources:
            for prior in common.read(ROOT/source):
                if prior.get("metric") == "worst_class_difference_pp":
                    continue
                keys = ("active_clients", "reference", "metric") if "metric" in prior else ("active_clients", "reference", "target_accuracy")
                row = next(r for r in rows if all(
                    float(r[k]) == float(prior[k]) if k in ("active_clients", "target_accuracy")
                    else str(r[k]) == prior[k] for k in keys))
                for key, value in row.items():
                    if key in keys or key not in prior:
                        continue
                    if value is None:
                        assert prior[key] == "", (source, key)
                    else:
                        assert np.isclose(float(value), float(prior[key]), rtol=1e-9, atol=1e-10), (source, key)


def endpoint_table(points):
    lines = [r"% Generated by build_calibrated_participation.py; do not edit.",
        r"\begin{table}[t]\centering\footnotesize\participationColor",
        r"\caption{\participationRev{Calibrated compact-CNN participation study: 50 clients, 1,800 rounds and ten paired seeds per cell. Accuracy is mean $\pm$ sample SD; CE and conservative total unicast Gbit are means.}}",
        r"\label{tab:calibrated-participation}", r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{llrrr}\toprule", r"Active & Method & Accuracy [\%] & Test CE & Gbit \\\midrule"]
    for active in ACTIVE:
        rows = [r for r in points if r["active_clients"] == active]
        best_acc = max(r["final_test_accuracy_mean"] for r in rows)
        best_ce = min(r["final_test_ce_mean"] for r in rows)
        best_cost = min(r["unicast_total_bits_mean"] for r in rows)
        for j, row in enumerate(rows):
            acc = f"{100*row['final_test_accuracy_mean']:.2f}\\pm{100*row['final_test_accuracy_std']:.2f}"
            ce = f"{row['final_test_ce_mean']:.3f}"
            cost = f"{row['unicast_total_bits_mean']/1e9:.3f}"
            if row["final_test_accuracy_mean"] == best_acc:
                acc = r"\mathbf{"+acc+"}"
            if row["final_test_ce_mean"] == best_ce:
                ce = r"\mathbf{"+ce+"}"
            if row["unicast_total_bits_mean"] == best_cost:
                cost = r"\mathbf{"+cost+"}"
            fields = [f"{active}/50" if j == 0 else "", common.TEX[row["method"]], f"${acc}$", f"${ce}$", f"${cost}$"]
            lines.append(" & ".join(r"\participationRev{"+x+"}" for x in fields)+r" \\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}",
        r"\par\smallskip\parbox{.98\columnwidth}{\footnotesize\participationRev{All methods transfer their compact-CNN calibrations without retuning. Cost includes returning-client and final synchronization. Bold marks the best means, without implying statistical superiority.}}", r"\end{table}"]
    return ("\n".join(lines)+"\n").encode()


def figure(curves, *, rounds=False):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7,
        "axes.labelsize": 7, "axes.titlesize": 8, "pdf.fonttype": 42,
        "ps.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(7.08, 2.65), sharey=True)
    for col, (ax, active) in enumerate(zip(axes, ACTIVE)):
        for method in METHODS:
            group = curves[active, method]
            x = np.array([[int(r["round"]) if rounds else int(r["unicast_total_bits"])/1e9 for r in c] for c in group])
            y = np.array([[100*float(r["test_accuracy"]) for r in c] for c in group])
            mean_x, mean_y, sd = x.mean(axis=0), y.mean(axis=0), y.std(axis=0, ddof=1)
            ax.plot(mean_x, mean_y, color=common.COLORS[method], ls=common.STYLES[method],
                lw=1.8 if method == "event" else 1, marker=common.MARKERS[method], markevery=5,
                ms=4.5 if method == "event" else 2.6, zorder=6 if method == "event" else 3)
            ax.fill_between(mean_x, mean_y-sd, mean_y+sd, color=common.COLORS[method], alpha=.08, linewidth=0)
        ax.set_title(f"({chr(97+col)}) {active}/50 active ({2*active}%)")
        ax.set_xlabel("Communication round" if rounds else "Total unicast [Gbit]")
        ax.set_ylim(8, 61); ax.set_yticks((10, 20, 30, 40, 50, 60)); ax.grid(alpha=.18)
        if rounds:
            ax.set_xticks((0, 600, 1200, 1800))
        else:
            ax.set_xscale("log"); ax.set_xlim(.03, 160 if active == 50 else 45 if active == 10 else 24)
    axes[0].set_ylabel("Test accuracy [%]")
    legend = [Line2D([0], [0], color=common.COLORS[m], ls=common.STYLES[m], marker=common.MARKERS[m],
        lw=1.5 if m == "event" else 1, ms=4 if m == "event" else 3, label=common.LABELS[m]) for m in METHODS]
    fig.legend(handles=legend, loc="upper center", ncol=5, frameon=False,
        bbox_to_anchor=(.52, 1.015), fontsize=7, handlelength=2.2, columnspacing=1.25)
    fig.tight_layout(rect=(0, 0, 1, .90), pad=.5, w_pad=.8)
    return common.pdf_bytes(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    freeze = check_freeze()
    runs, curves, hits = load()
    numerical = numerical_products(runs, curves, hits)
    reconcile(numerical)
    output = {"evidence/calibrated_participation_"+name+".csv": common.csv_bytes(rows)
              for name, rows in numerical.items()}
    output.update({"generated/calibrated_participation_results.tex": endpoint_table(numerical["endpoints"]),
        "figures/calibrated_participation_trajectories.pdf": figure(curves),
        "figures/calibrated_participation_rounds.pdf": figure(curves, rounds=True)})
    for name, content in output.items():
        path = PAPER/name
        if args.check:
            assert path.is_file() and path.read_bytes() == content, "Stale participation product: "+name
        else:
            path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(content)
    print(f"{'Validated' if args.check else 'Rebuilt'} {len(output)} products; 150 fits; 36 target contrasts; {len(freeze['files'])} frozen inputs; no training.")


if __name__ == "__main__":
    main()
