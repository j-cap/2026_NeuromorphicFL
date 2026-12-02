"""Audit the completed 150-fit participation confirmation without training.

Rebuild the original summaries in a temporary copy, independently reconstruct
all catch-up/terminal costs and paired statistics, and preserve original files.
Only analysis_confirmation_independent_* derivatives are written. --check is
read-only and verifies those derivatives against the original evidence.
"""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import csv
import io
import json
import math
from pathlib import Path
import shutil
import statistics
import tempfile

import numpy as np
import pandas as pd
import confirmed_participation as study
import confirmed_participation_analysis as original
import confirmed_participation_data as data

PREFIX = "analysis_confirmation_independent_"
RESULTS_COMMIT = "abc0e1259b3f6427415acadbb27b9a2167a13fc8"
CSV_PRODUCTS = ("coverage", "runs", "history", "endpoint_summary", "paired_endpoints",
                "target_crossings", "paired_targets")
T95 = {**original.T95}



def read(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def original_paths(out):
    return sorted(p for p in out.iterdir() if p.suffix in {".csv", ".json"}
                  and not p.name.startswith(PREFIX))


def close(a, b):
    assert math.isclose(float(a), float(b), rel_tol=1e-10, abs_tol=1e-11), (a, b)


def compare_csv(path, rebuilt):
    a = pd.read_csv(path, float_precision="round_trip", keep_default_na=False)
    b = pd.read_csv(rebuilt, float_precision="round_trip", keep_default_na=False)
    # Local/ignored checkpoint progress is display-only; receipts prove completion.
    if path.name == "confirmation_coverage.csv":
        a = a.drop(columns="latest_checkpoint_round")
        b = b.drop(columns="latest_checkpoint_round")
    assert a.shape == b.shape and a.columns.tolist() == b.columns.tolist(), path.name
    for key in a:
        populated = a[key].astype(str).ne("")
        assert populated.equals(b[key].astype(str).ne("")), (path.name, key, "missingness")
        try:
            x = pd.to_numeric(a.loc[populated, key], errors="raise")
            y = pd.to_numeric(b.loc[populated, key], errors="raise")
        except (ValueError, TypeError):
            assert a[key].astype(str).tolist() == b[key].astype(str).tolist(), (path.name, key)
        else:
            assert np.allclose(x, y, rtol=1e-10, atol=1e-11), (path.name, key)


def csv_bytes(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows({k: format(v, ".12g") if isinstance(v, float) else v
                     for k, v in row.items()} for row in rows)
    return stream.getvalue().encode()


def paired(a, b, *, log=False):
    assert len(a) == len(b)
    if not a:
        return None, None, None
    values = [math.log(x/y) if log else x-y for x, y in zip(a, b)]
    center = statistics.mean(values)
    half = T95[len(values)]*statistics.stdev(values)/math.sqrt(len(values))
    return tuple(math.exp(x) if log else x for x in (center, center-half, center+half))


def check_interval(source, values):
    for key, value in zip(("estimate", "ci95_low", "ci95_high"), values):
        if value is None:
            assert source[key] == "", (key, source)
        else:
            close(value, source[key])


def audit(out):
    paths = original_paths(out)
    originals = {p.name: data.file_hash(p) for p in paths}
    assert len(originals) == 705, ("Unexpected original file coverage",len(originals))
    science = study.load_contract(out)
    assert science["protocol"]["fixed_settings"] == "confirmed_CNN_validation_selected_points_transferred_without_retuning"
    freeze = json.loads((out/"confirmation_freeze.json").read_text())
    assert freeze["contract_sha256"] == data.digest(science)
    assert freeze["frozen_configs"] == science["protocol"]["configs"]
    assert freeze["targets"] == list(study.TARGETS)
    assert freeze["official_test_parsed_by_campaign_before_this_freeze"] is False
    assert freeze["confirmation_development_checkpoint_reuse"] is False
    assert freeze["pilot_receipts_sha256"] == {
        study.stem(job): data.file_hash(study.paths(job, out)["receipt"])
        for job in study.jobs_for("pilot")}
    for seed in (data.DEV_SEED, *data.SEEDS):
        manifest = json.loads((out/f"partition_p{seed}.json").read_text())
        size = 900 if seed == data.DEV_SEED else 1000
        counts = np.full((50, 10), size//20)
        counts[np.arange(50), np.arange(50) % 10] = 11*size//20
        assert np.array_equal(counts, manifest["class_counts"])
        assert manifest["training_examples"] == 50*size
        assert manifest["validation_examples"] == (5000 if seed == data.DEV_SEED else 0)
        assert manifest["split_seed"] == (23000 if seed == data.DEV_SEED else None)
        assert json.loads((out/f"schedule_p{seed}.json").read_text()) == data.schedule_manifest(seed)
    # Validate all pilot stages and every reused fit against its original numbers.
    pilot_rounds, reused_pilot, reused_confirmation = 0, 0, 0
    import calibrated_participation as legacy
    old_science = legacy.load_contract(study.LEGACY, check_runtime=False)
    assert science["runtime"] == old_science["runtime"]
    assert study.effective_stc(science["protocol"]["configs"]["stc"]) == study.effective_stc(old_science["protocol"]["configs"]["stc"])
    for phase in ("pilot", "confirmation"):
        for job in study.jobs_for(phase):
            receipt = study.read_receipt(job, science, out)
            assert receipt is not None and receipt["state"] == "complete", job
            if phase == "pilot":
                pilot_rounds += len(study.read_tables(job, science, out)["rounds"])
            if receipt.get("evidence_origin") == "verified_reuse":
                assert job[2] == "stc"
                assert receipt["reuse"]["effective_config"] == study.effective_stc(study.configs()["stc"])
                original_tables = legacy.read_tables(job, old_science, study.LEGACY)
                copied_tables = study.read_tables(job, science, out)
                source_identity = legacy.read_receipt(job, old_science, study.LEGACY)["identity"]
                assert receipt["reuse"]["original_identity"] == source_identity
                for kind, table in original_tables.items():
                    fields = [k for k in table if k not in source_identity]
                    pd.testing.assert_frame_equal(table[fields], copied_tables[kind][fields], check_exact=True)
                if phase == "pilot":
                    reused_pilot += 1
                else:
                    reused_confirmation += 1
    assert (pilot_rounds,reused_pilot,reused_confirmation) == (4500,3,30)
    with tempfile.TemporaryDirectory(prefix="confirmed_participation_rebuild_") as folder:
        shadow = Path(folder)
        for path in paths:
            shutil.copy2(path, shadow/path.name)
        with redirect_stdout(io.StringIO()):
            original.analyze("confirmation", shadow)
        for name in CSV_PRODUCTS:
            compare_csv(out/f"confirmation_{name}.csv", shadow/f"confirmation_{name}.csv")
        for suffix in ("completion", "analysis_audit"):
            a = json.loads((out/f"confirmation_{suffix}.json").read_text())
            b = json.loads((shadow/f"confirmation_{suffix}.json").read_text())
            if suffix == "analysis_audit":
                a.pop("derived_csv_sha256"); b.pop("derived_csv_sha256")
            assert a == b, suffix
    endpoints, costs, crossings = [], [], []
    final_rows, hit_rows = {}, {}
    fingerprints, raw_count, sampled_count = set(), 0, 0
    checkpoint, initial = 32*20570+64, 50*(32*20570+64)
    for job in study.jobs_for("confirmation"):
        receipt = study.read_receipt(job, science, out)
        assert receipt is not None and receipt["state"] == "complete", job
        study.read_tables(job, science, out)
        _, active, method, seed = job
        files = study.paths(job, out)
        rounds, history, summary = read(files["rounds"]), read(files["history"]), read(files["summary"])[0]
        schedule = data.schedule_for(seed, active)
        cursors, prefix = [0]*50, [0]
        cumulative = {"cumulative_update_uplink_bits": 0, "cumulative_request_bits": 0,
            "cumulative_current_downlink_bits": 0, "cumulative_catchup_replay_bits": 0,
            "cumulative_catchup_checkpoint_bits": 0}
        by_round = {int(row["round"]): row for row in history}
        for row in rounds:
            rnd = int(row["round"])
            expected = {"catchup_replay_bits": 0, "catchup_checkpoint_bits": 0,
                "catchup_replay_clients": 0, "catchup_checkpoint_clients": 0, "current_clients": 0}
            for client in schedule[rnd-1]:
                client = int(client)
                if cursors[client] == rnd-1:
                    expected["current_clients"] += 1
                else:
                    missed = prefix[-1]-prefix[cursors[client]]
                    kind = "replay" if missed <= checkpoint else "checkpoint"
                    expected["catchup_"+kind+"_bits"] += min(missed, checkpoint)
                    expected["catchup_"+kind+"_clients"] += 1
                cursors[client] = rnd
            for key, value in expected.items():
                assert int(row[key]) == value, (job, rnd, key)
            up, down = int(row["codec_uplink_bits"]), int(row["exact_downlink_bits"])
            assert up % 8 == down % 8 == 0
            assert int(row["coordinate_events"]) <= active*20570
            if method == "dense":
                assert up == active*checkpoint and down == checkpoint
            elif method in ("event", "strom", "ef_topk"):
                assert down == min(int(row["aggregate_downlink_bits"]), int(row["ordered_downlink_bits"]))
                if method != "ef_topk":
                    assert up >= 128*int(row["nonempty_uplink_messages"])
            prefix.append(prefix[-1]+down)
            cumulative["cumulative_update_uplink_bits"] += up
            cumulative["cumulative_request_bits"] += 32*active
            cumulative["cumulative_current_downlink_bits"] += active*down
            cumulative["cumulative_catchup_replay_bits"] += expected["catchup_replay_bits"]
            cumulative["cumulative_catchup_checkpoint_bits"] += expected["catchup_checkpoint_bits"]
            for key, value in cumulative.items():
                assert int(row[key]) == value, (job, rnd, key)
            operational = initial+sum(cumulative.values())
            assert int(row["operational_total_bits"]) == operational
            assert int(row["local_sgd_steps"]) == rnd*active*5
            assert int(row["sampled_training_examples"]) == rnd*active*5*32
            if rnd in by_round:
                saved = by_round[rnd]
                terminal = {"terminal_downlink_bits": 0, "terminal_request_bits": 0,
                    "terminal_replay_clients": 0, "terminal_checkpoint_clients": 0}
                for last in cursors:
                    if last != rnd:
                        missed = prefix[-1]-prefix[last]
                        kind = "replay" if missed <= checkpoint else "checkpoint"
                        terminal["terminal_downlink_bits"] += min(missed, checkpoint)
                        terminal["terminal_request_bits"] += 32
                        terminal["terminal_"+kind+"_clients"] += 1
                for key, value in terminal.items():
                    assert int(saved[key]) == value, (job, rnd, key)
                terminal_total = terminal["terminal_downlink_bits"]+terminal["terminal_request_bits"]
                uplink = cumulative["cumulative_update_uplink_bits"]+cumulative["cumulative_request_bits"]+terminal["terminal_request_bits"]
                assert int(saved["terminal_catchup_bits"]) == terminal_total
                assert int(saved["unicast_total_bits"]) == operational+terminal_total
                assert int(saved["uplink_bits"]) == uplink
                assert int(saved["unicast_downlink_bits"]) == operational+terminal_total-uplink
                assert int(saved["initial_sync_bits"]) == initial
                assert int(saved["terminal_verified_clients"]) == 50
                assert saved["model_sha256"] == row["model_sha256"]
                sampled_count += 1
            fingerprints.add(row["model_sha256"])
        raw_count += len(rounds)
        final = history[-1]
        final_rows[active, method, seed] = summary
        endpoints.append({"active_clients": active, "method": method, "partition_seed": seed,
            "accuracy_percent": 100*float(summary["final_test_accuracy"]),
            "test_ce": float(summary["final_test_ce"]),
            "worst_class_accuracy_percent": 100*float(summary["final_test_worst_class_accuracy"]),
            "total_unicast_Gbit": int(summary["unicast_total_bits"])/1e9,
            "operational_Gbit": int(summary["operational_total_bits"])/1e9,
            "local_sgd_steps": int(summary["local_sgd_steps"])})
        costs.append({"active_clients": active, "method": method, "partition_seed": seed,
            **{key: int(final[key]) for key in ("initial_sync_bits", *cumulative,
                "terminal_downlink_bits", "terminal_request_bits", "terminal_catchup_bits", "unicast_total_bits")},
            "catchup_share_percent": 100*(cumulative["cumulative_catchup_replay_bits"]+
                cumulative["cumulative_catchup_checkpoint_bits"])/int(final["unicast_total_bits"]),
            "terminal_share_percent": 100*int(final["terminal_catchup_bits"])/int(final["unicast_total_bits"]),
            **{key: sum(int(row[key]) for row in rounds) for key in (
                "catchup_checkpoint_clients", "catchup_replay_clients", "current_clients")}})
        for target in study.TARGETS:
            hit = next((h for h in history if float(h["test_accuracy"]) >= target), None)
            hit_rows[active, method, seed, target] = hit
            crossings.append({"active_clients": active, "method": method, "partition_seed": seed,
                "target_accuracy": target, "reached": hit is not None,
                "final_above_target": float(summary["final_test_accuracy"]) >= target,
                "first_saved_round": int(hit["round"]) if hit else None,
                "conservative_bits": int(hit["unicast_total_bits"]) if hit else None,
                "operational_bits": int(hit["operational_total_bits"]) if hit else None})
    endpoint_summary, effects, targets = [], [], []
    source_summary = read(out/"confirmation_endpoint_summary.csv")
    source_effects = read(out/"confirmation_paired_endpoints.csv")
    source_targets = read(out/"confirmation_paired_targets.csv")
    for active in data.ACTIVE:
        for method in study.METHODS:
            subset = [r for r in endpoints if r["active_clients"] == active and r["method"] == method]
            aggregate = {"active_clients": active, "method": method, "complete": len(subset)}
            for field in ("accuracy_percent", "test_ce", "worst_class_accuracy_percent",
                          "total_unicast_Gbit", "operational_Gbit", "local_sgd_steps"):
                values = [r[field] for r in subset]
                aggregate[field+"_mean"] = statistics.mean(values)
                aggregate[field+"_sd"] = statistics.stdev(values)
            endpoint_summary.append(aggregate)
            source = next(r for r in source_summary if int(r["active_clients"]) == active and r["method"] == method)
            for field in ("final_test_accuracy", "final_test_ce", "unicast_total_bits", "operational_total_bits",
                "uplink_bits", "unicast_downlink_bits", "initial_sync_bits", "cumulative_catchup_replay_bits",
                "cumulative_catchup_checkpoint_bits", "terminal_catchup_bits", "local_sgd_steps"):
                values = [float(final_rows[active, method, seed][field]) for seed in data.SEEDS]
                close(statistics.mean(values), source[field+"_mean"])
                close(statistics.stdev(values), source[field+"_std"])
            if method == "event":
                continue
            for metric, field, scale, log in (
                ("accuracy_difference_pp", "final_test_accuracy", 100, False),
                ("ce_difference", "final_test_ce", 1, False),
                ("unicast_ratio", "unicast_total_bits", 1, True),
                ("operational_ratio", "operational_total_bits", 1, True),
                ("uplink_ratio", "uplink_bits", 1, True),
                ("downlink_ratio", "unicast_downlink_bits", 1, True),
                ("worst_class_difference_pp", "final_test_worst_class_accuracy", 100, False)):
                a = [scale*float(final_rows[active, "event", seed][field]) for seed in data.SEEDS]
                b = [scale*float(final_rows[active, method, seed][field]) for seed in data.SEEDS]
                estimate, low, high = paired(a, b, log=log)
                effect = {"active_clients": active, "reference": method, "metric": metric, "n": 10,
                    "estimate": estimate, "ci95_low": low, "ci95_high": high,
                    "event_fewer_bits": sum(x < y for x, y in zip(a, b)) if log else None,
                    "saving_percent": 100*(1-estimate) if log else None,
                    "saving_ci95_low": 100*(1-high) if log else None,
                    "saving_ci95_high": 100*(1-low) if log else None}
                effects.append(effect)
                if metric != "worst_class_difference_pp":
                    source = next(r for r in source_effects if int(r["active_clients"]) == active
                                  and r["reference"] == method and r["metric"] == metric)
                    assert int(source["n_complete_pairs"]) == 10 and source["status"] == "complete"
                    check_interval(source, (estimate, low, high))
                    if log:
                        assert int(source["event_fewer_bits"]) == effect["event_fewer_bits"]
                        for key in ("saving_percent", "saving_ci95_low", "saving_ci95_high"):
                            close(effect[key], source[key])
            for target in study.TARGETS:
                pairs = [(hit_rows[active, "event", seed, target], hit_rows[active, method, seed, target])
                         for seed in data.SEEDS]
                common = [(a, b) for a, b in pairs if a is not None and b is not None]
                estimate, low, high = paired([int(a["unicast_total_bits"]) for a, _ in common],
                                            [int(b["unicast_total_bits"]) for _, b in common], log=True)
                result = {"active_clients": active, "reference": method, "target_accuracy": target,
                    "event_reached": sum(a is not None for a, _ in pairs),
                    "reference_reached": sum(b is not None for _, b in pairs), "common_hits": len(common),
                    "estimate": estimate, "ci95_low": low, "ci95_high": high,
                    "saving_percent": 100*(1-estimate) if estimate is not None else None,
                    "saving_ci95_low": 100*(1-high) if high is not None else None,
                    "saving_ci95_high": 100*(1-low) if low is not None else None,
                    "event_fewer_bits": sum(int(a["unicast_total_bits"]) < int(b["unicast_total_bits"]) for a, b in common),
                    "earlier": sum(int(a["round"]) < int(b["round"]) for a, b in common),
                    "same_sampled_round": sum(a["round"] == b["round"] for a, b in common),
                    "later": sum(int(a["round"]) > int(b["round"]) for a, b in common)}
                targets.append(result)
                source = next(r for r in source_targets if int(r["active_clients"]) == active
                              and r["reference"] == method and float(r["target_accuracy"]) == target)
                check_interval(source, (estimate, low, high))
                for key in ("event_reached", "reference_reached", "common_hits", "event_fewer_bits",
                            "earlier", "same_sampled_round", "later"):
                    assert int(source[key]) == result[key], (active, method, target, key)
    assert raw_count == 270000 and sampled_count == 4650
    assert originals == {p.name: data.file_hash(p) for p in paths}, "Original evidence changed"
    evidence = {"status": "closed_confirmation_protocol_accounting_and_statistics_verified",
        "original_results_commit": RESULTS_COMMIT, "contract_sha256": data.digest(science),
        "source_hashes_verified": len(science["source_hashes"]), "complete_fits": 150,
        "complete_validation_pilots": 15, "validated_pilot_round_records": pilot_rounds,
        "verified_reused_STC_confirmation_fits": reused_confirmation,
        "verified_reused_STC_pilot_fits": reused_pilot,
        "all_reused_numeric_records_identical_to_original_evidence": True,
        "raw_round_records": raw_count, "sampled_fingerprints": sampled_count,
        "distinct_round_fingerprints": len(fingerprints), "seed_pairs_per_cell": 10,
        "original_numerical_csv_products_reproduced": list(CSV_PRODUCTS),
        "transient_progress_field_excluded": "confirmation_coverage.latest_checkpoint_round",
        "independent_round_by_round_catchup_and_all_sampled_terminal_costs_verified": True,
        "independent_paired_endpoint_statistics_verified": 72,
        "independent_paired_target_statistics_verified": 36,
        "additional_descriptive_worst_class_contrasts": 12,
        "intervals": "descriptive_unadjusted_95pct_paired_Student_t_log_cost_ratios",
        "model_reconstruction_scope": "source-pinned runner assertions and recorded flags; model arrays/wire journals not committed",
        "actual_model_training_or_dataset_loading": False, "all_original_files_unchanged": True,
        "original_files_sha256": originals}
    products = {PREFIX+name+".csv": csv_bytes(rows) for name, rows in (
        ("endpoints", endpoints), ("endpoint_summary", endpoint_summary), ("cost_breakdown", costs),
        ("crossings", crossings), ("effects", effects), ("targets", targets))}
    products[PREFIX+"audit.json"] = (json.dumps(evidence, indent=2, sort_keys=True)+"\n").encode()
    return products


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--out", type=Path, default=study.OUT)
    args = parser.parse_args()
    products = audit(args.out)
    for name, content in products.items():
        path = args.out/name
        if args.check:
            assert path.read_bytes() == content, f"Stale derivative: {name}"
        else:
            path.write_bytes(content)
    print("Verified 150 confirmation fits, 15 pilots, 33 exact STC reuses, 270000 confirmation rounds, 4650 saved evaluations, exact catch-up/terminal accounting and paired statistics; original files unchanged.")


if __name__ == "__main__":
    main()
