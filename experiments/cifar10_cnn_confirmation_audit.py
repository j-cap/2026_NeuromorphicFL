"""Audit the new CNN calibration and confirmation without images or training.

Verify every stage CSV and receipt, reconstruct promotion/selection from raw
validation evaluations, check accounting and fingerprints independently, and
rebuild the saved numerical analysis in a temporary directory.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import redirect_stdout
import io
import json
import math
from pathlib import Path
import shutil
import statistics
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from scipy.stats import t
import cifar10_cnn_calibrated as study
import cifar10_cnn_analysis as analysis
from cifar10_cnn_data import digest, file_hash

PREFIX = "analysis_confirmation_"
RESULTS_COMMIT = "6f938a0478d84ae3ba8325440deddbe35f2675c7"
PRODUCTS = ("confirmation_coverage.csv", "confirmation_completion.json",
            "confirmation_runs.csv", "confirmation_history.csv", "endpoint_summary.csv",
            "paired_endpoints.csv", "target_crossings.csv", "paired_targets.csv", "analysis_audit.json")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read(path):
    return pd.read_csv(path, float_precision="round_trip", dtype={"model_sha256": str})


def close(a, b):
    require(np.allclose(a, b, rtol=1e-9, atol=1e-10, equal_nan=True), "Numeric reproduction differs")


def compare_file(a, b):
    if a.suffix == ".json":
        require(json.loads(a.read_text()) == json.loads(b.read_text()), "JSON reproduction differs: " + a.name)
        return
    x, y = read(a), read(b)
    require(x.columns.tolist() == y.columns.tolist() and x.shape == y.shape, "CSV schema differs: " + a.name)
    for column in x:
        if pd.api.types.is_integer_dtype(x[column]) and pd.api.types.is_integer_dtype(y[column]):
            require(np.array_equal(x[column], y[column]), "Integer reproduction differs: " + column)
        elif pd.api.types.is_numeric_dtype(x[column]) and pd.api.types.is_numeric_dtype(y[column]):
            close(x[column], y[column])
        else:
            require(x[column].fillna("<missing>").astype(str).tolist() ==
                    y[column].fillna("<missing>").astype(str).tolist(), "Text reproduction differs: " + column)


def interval(a, b, *, ratio=False):
    pairs = list(zip(a, b))
    require(len(a) == len(b), "Unpaired observations")
    if not pairs:
        return None, None, None
    values = [math.log(float(x) / float(y)) if ratio else float(x) - float(y) for x, y in pairs]
    center = statistics.fmean(values)
    estimate = math.exp(center) if ratio else center
    if len(values) == 1:
        return estimate, None, None
    half = float(t.ppf(.975, len(values) - 1)) * statistics.stdev(values) / math.sqrt(len(values))
    return ((estimate, math.exp(center - half), math.exp(center + half)) if ratio else
            (estimate, center - half, center + half))


def audit(out, *, check=False):
    out = Path(out)
    inventory = {p.name: file_hash(p) for p in out.iterdir()
                 if p.is_file() and p.suffix in (".csv", ".json") and not p.name.startswith(PREFIX)}
    science = study.load_contract(out, check_runtime=False)
    selection = study.verify_selection(science, out)
    selection_sha = digest(selection)
    promotion = json.loads((out / "promotion.json").read_text())
    promoted = [study.BY_ID[name] for method in study.METHODS for name in promotion["selected"][method]]
    expected = {(p.point_id, "development", study.DEV_SEED, study.SCREEN) for p in study.POINTS}
    expected |= {(p.point_id, "development", study.DEV_SEED, study.FINAL) for p in promoted}
    expected |= {(selection["selected"][method][0], "confirmation", seed, study.FINAL)
                 for method in study.METHODS for seed in study.SEEDS}
    initial = 32 * 20570 + 64
    development = json.loads((out / "development_partition.json").read_text())
    class_counts = np.full((10, 10), 225)
    np.fill_diagonal(class_counts, 2475)
    require(development["training_examples"] == 45000 and development["validation_examples"] == 5000
            and np.array_equal(development["class_counts"], class_counts), "Development allocation differs")
    full_counts = np.full((10, 10), 250)
    np.fill_diagonal(full_counts, 2750)
    counts, actual, stages, run_rows, crossings = Counter(), set(), {}, [], []
    raw_csvs, records, fingerprints = 0, 0, 0
    for receipt_path in sorted(out.glob("*_receipt.json")):
        receipt = json.loads(receipt_path.read_text())
        meta = receipt["identity"]
        point = study.BY_ID[meta["point_id"]]
        phase, seed, horizon = meta["phase"], int(meta["partition_seed"]), int(meta["stage_horizon"])
        key = point.point_id, phase, seed, horizon
        require(key in expected and key not in actual, "Unexpected or duplicate stage")
        actual.add(key)
        counts[phase, horizon, receipt["state"]] += 1
        require(receipt["state"] == "complete", "Non-complete stage")
        require(meta == study.identity(point, phase, seed, horizon, science,
                                      selection_sha=selection_sha if phase == "confirmation" else None),
                "Stage identity differs")
        manifest = receipt["data_manifest"]
        if phase == "development":
            require(manifest == {**development, "scope": "validation"}, "Development manifest differs")
        else:
            require(manifest == json.loads((out / f"confirmation_partition_p{seed}.json").read_text()),
                    "Confirmation manifest differs")
            require(manifest["training_examples"] == 50000 and manifest["validation_examples"] == 0
                    and manifest["scope"] == "test" and np.array_equal(manifest["class_counts"], full_counts),
                    "Confirmation allocation differs")
        paths = study.stage_paths(point, phase, seed, horizon, out)
        for kind in ("rounds", "evaluation", "history", "summary"):
            require(file_hash(paths[kind]) == receipt["sha256"][kind], "Raw hash differs: " + paths[kind].name)
            raw_csvs += 1
        rounds, evaluation, history, summary = [read(paths[k]) for k in ("rounds", "evaluation", "history", "summary")]
        require(rounds["round"].tolist() == list(range(1, horizon + 1)), "Round coverage differs")
        evaluated = [1] + list(range(60, horizon + 1, 60))
        require(evaluation["round"].tolist() == evaluated and history["round"].tolist() == evaluated,
                "Evaluation coverage differs")
        require(rounds.method.eq(point.method).all() and rounds.roundtrip_verified.eq(True).all()
                and rounds.model_sha256.str.fullmatch("[0-9a-f]{64}").all(), "Model/wire coverage differs")
        require(not any(c.startswith("test_") for c in evaluation) if phase == "development" else True,
                "Test metric in development stage")
        for frame in (rounds, evaluation, history, summary):
            for name, value in meta.items():
                require(frame[name].isna().all() if value is None else frame[name].eq(value).all(),
                        "Table identity differs: " + name)
        require(rounds.codec_uplink_bits.ge(0).all() and rounds.exact_downlink_bits.gt(0).all()
                and (rounds.codec_uplink_bits % 8).eq(0).all()
                and (rounds.exact_downlink_bits % 8).eq(0).all(), "Invalid frame length")
        if point.method == "dense":
            require(rounds.codec_uplink_bits.eq(10 * initial).all() and rounds.exact_downlink_bits.eq(initial).all(),
                    "Dense frame accounting differs")
        if point.method in ("event", "strom"):
            require(rounds.codec_uplink_bits.ge(128 * rounds.active_clients).all()
                    and rounds.exact_downlink_bits.le(rounds.aggregate_downlink_bits).all()
                    and rounds.exact_downlink_bits.le(rounds.ordered_downlink_bits).all(), "Pulse frame bound differs")
        metrics = [c for c in evaluation if c.startswith(("test_", "validation_")) or
                   c in ("train_ce", "train_objective", "parameter_l2_norm")]
        require(np.isfinite(evaluation[metrics]).all().all(), "Nonfinite metric")
        up, stream = 0, 0
        by_round = {}
        for row in rounds.itertuples(index=False):
            up += int(row.codec_uplink_bits)
            stream += int(row.exact_downlink_bits)
            by_round[row.round] = dict(uplink_bits=up, server_stream_bits=stream,
                unicast_downlink_bits=10 * (initial + 32 * row.round + stream),
                unicast_total_bits=up + 10 * (initial + 32 * row.round + stream),
                broadcast_total_bits=up + initial + stream)
        reference_fingerprints = rounds.set_index("round").model_sha256.loc[evaluated].tolist()
        require(evaluation.model_sha256.tolist() == history.model_sha256.tolist() == reference_fingerprints,
                "Evaluation model fingerprint differs")
        for idx, row in history.iterrows():
            for name, value in by_round[int(row["round"])].items():
                require(int(row[name]) == value, "Independent traffic sum differs: " + name)
            for name in metrics:
                require(float(row[name]) == float(evaluation.iloc[idx][name]), "Metric/history differs")
        require(len(summary) == 1, "Invalid final summary")
        last = summary.iloc[0]
        for name, value in by_round[horizon].items():
            require(int(last[name]) == value, "Independent endpoint cost differs")
        for name in metrics:
            field = "final_" + name if name.startswith(("train_", "test_", "validation_")) else name
            require(float(last[field]) == float(evaluation.iloc[-1][name]), "Final metric differs")
        require(last.model_sha256 == rounds.iloc[-1].model_sha256, "Final fingerprint differs")
        records += len(rounds)
        fingerprints += len(evaluation)
        stages[key] = {"point_id": point.point_id, "method": point.method,
                       "validation_ce": float(evaluation.iloc[-1].validation_ce) if phase == "development" else None,
                       "unicast_total_bits": by_round[horizon]["unicast_total_bits"]}
        if phase == "confirmation":
            run_rows.append(last.to_dict())
            for target in study.TARGETS:
                hit = evaluation[evaluation.test_accuracy >= target]
                rnd = None if hit.empty else int(hit.iloc[0]["round"])
                crossings.append({"method": point.method, "partition_seed": seed, "target_accuracy": target,
                                  "reached": rnd is not None, "round": rnd,
                                  "unicast_total_bits": None if rnd is None else by_round[rnd]["unicast_total_bits"]})
    require(actual == expected and raw_csvs == 620, "Incomplete stage inventory")
    for method in study.METHODS:
        rank = lambda row: (row["validation_ce"], row["unicast_total_bits"], row["point_id"])
        screens = [v for k, v in stages.items() if k[1] == "development" and k[3] == study.SCREEN and v["method"] == method]
        require([v["point_id"] for v in sorted(screens, key=rank)[:3]] == promotion["selected"][method],
                "Independent screen promotion differs")
        finals = [v for k, v in stages.items() if k[1] == "development" and k[3] == study.FINAL and v["method"] == method]
        require(min(finals, key=rank)["point_id"] == selection["selected"][method][0], "Independent final selection differs")
    runs = pd.DataFrame(run_rows).sort_values(["method", "partition_seed"])
    crossing_frame = pd.DataFrame(crossings).sort_values(["method", "partition_seed", "target_accuracy"])
    original_crossings = read(out / "target_crossings.csv").sort_values(["method", "partition_seed", "target_accuracy"])
    require(crossing_frame.reached.tolist() == original_crossings.reached.tolist(), "Target attainment differs")
    close(crossing_frame["round"], original_crossings["round"])
    close(crossing_frame.unicast_total_bits, original_crossings.unicast_total_bits)
    event = runs[runs.method == "event"].set_index("partition_seed").sort_index()
    endpoint_file, target_file = read(out / "paired_endpoints.csv"), read(out / "paired_targets.csv")
    for method in study.METHODS:
        if method == "event":
            continue
        baseline = runs[runs.method == method].set_index("partition_seed").sort_index()
        for metric, field, scale, ratio in (("accuracy_difference_pp", "final_test_accuracy", 100, False),
                ("ce_difference", "final_test_ce", 1, False), ("unicast_ratio", "unicast_total_bits", 1, True),
                ("upload_ratio", "uplink_bits", 1, True), ("download_ratio", "unicast_downlink_bits", 1, True),
                ("broadcast_ratio", "broadcast_total_bits", 1, True)):
            row = endpoint_file[(endpoint_file.reference == method) & (endpoint_file.metric == metric)].iloc[0]
            close(interval(scale * event[field], scale * baseline[field], ratio=ratio),
                  [row.estimate, row.ci95_low, row.ci95_high])
        for target in study.TARGETS:
            a = crossing_frame[(crossing_frame.method == "event") & np.isclose(crossing_frame.target_accuracy, target)].set_index("partition_seed").sort_index()
            b = crossing_frame[(crossing_frame.method == method) & np.isclose(crossing_frame.target_accuracy, target)].set_index("partition_seed").sort_index()
            common = a.reached & b.reached
            row = target_file[(target_file.reference == method) & np.isclose(target_file.target_accuracy, target)].iloc[0]
            require(int(row.common_hits) == int(common.sum()), "Paired target denominator differs")
            close(interval(a.loc[common, "unicast_total_bits"], b.loc[common, "unicast_total_bits"], ratio=True),
                  [row.estimate, row.ci95_low, row.ci95_high])
    with tempfile.TemporaryDirectory(prefix="cnn_confirmation_rebuild_") as folder:
        shadow = Path(folder)
        for name in inventory:
            shutil.copyfile(out / name, shadow / name)
        with redirect_stdout(io.StringIO()):
            analysis.analyze(shadow)
        for name in PRODUCTS:
            compare_file(out / name, shadow / name)
    require(inventory == {name: file_hash(out / name) for name in inventory}, "Original evidence changed during audit")
    report = {"results_commit": RESULTS_COMMIT, "contract_sha256": digest(science),
              "selection_sha256": selection_sha, "verified_training_sources": len(science["source_hashes"]),
              "screen_stages": 90, "continued_stages": 15, "confirmation_runs": 50,
              "raw_stage_csvs": raw_csvs, "raw_stage_round_records": records,
              "sampled_stage_fingerprints": fingerprints, "exact_continuation_prefixes": 15,
              "unique_calibration_rounds": 72000, "confirmation_rounds": 90000,
              "rebuilt_numerical_products": list(PRODUCTS), "independent_accounting": True,
              "independent_selection_and_statistics": True, "all_original_text_files_unchanged": True,
              "training_or_image_access": False,
              "final_cost_wins": {m: int((event.unicast_total_bits < runs[runs.method == m].set_index("partition_seed").sort_index().unicast_total_bits).sum())
                                  for m in study.METHODS if m != "event"}}
    destination = out / (PREFIX + "audit.json")
    if check:
        require(json.loads(destination.read_text()) == report, "Saved audit product differs")
    else:
        study.atomic_json(destination, report)
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=study.OUT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    audit(args.out, check=args.check)
