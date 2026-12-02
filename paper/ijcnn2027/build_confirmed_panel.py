"""Rebuild the confirmed three-architecture figures/tables; no training.

python paper/ijcnn2027/build_confirmed_panel.py
python paper/ijcnn2027/build_confirmed_panel.py --check

Replace only the historical CNN comparison. Immutable prior builders and result
files remain intact. Independently reconstruct per-seed endpoints and crossings,
and reconcile the unchanged ResNet/MLP statistics against their earlier freeze.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import build_calibrated_core as old

REPO, PAPER = old.REPO, old.PAPER
FREEZE = PAPER/"evidence/confirmed_panel_freeze.json"
METHODS = old.METHODS
LABELS = {**old.LABELS, "dense": "FedAvg"}
TEX = {**old.TEX, "dense": "FedAvg"}
SHORT = {"strom": "Ström", "stc": "STC", "ef_topk": "EF-TopK", "dense": "FedAvg"}
PANELS = {
    "compact_cnn": ("CNN", "CIFAR-10", 1800, (45, 50, 55)),
    "resnet14": ("ResNet-14", "CIFAR-10", 1800, (45, 50, 55)),
    "fmnist_mlp": ("MLP", "Fashion-MNIST", 1500, (80, 85, 87)),
}
ROOTS = {"compact_cnn": "cifar10_cnn_calibrated_v1", "resnet14": "resnet14_core_confirmation_v1",
         "fmnist_mlp": "fmnist_mlp_calibrated_v1"}
SEEDS = {"compact_cnn": range(15100, 16100, 100), "resnet14": range(7100, 8100, 100),
         "fmnist_mlp": range(11100, 12100, 100)}
T95 = {2:12.706204736432095,3:4.302652729696142,4:3.182446305284263,
       5:2.7764451051977987,6:2.570581835636314,7:2.4469118511449692,
       8:2.3646242515927844,9:2.306004135204166,10:2.2621571628540993}

def file_hash(path):
    data = path.read_bytes()
    if path.suffix.lower() in {".py", ".csv", ".json", ".md", ".txt", ".tex", ".bib"}:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()

def paired(a, b, log=False):
    assert len(a) == len(b) and 2 <= len(a) <= 10
    values = np.log(np.array(a) / np.array(b)) if log else np.array(a) - np.array(b)
    estimate = float(values.mean())
    half = T95[len(values)] * float(values.std(ddof=1)) / np.sqrt(len(values))
    return tuple(float(np.exp(x)) if log else x for x in (estimate, estimate-half, estimate+half))

def check_freeze():
    freeze = json.loads(FREEZE.read_text(encoding="utf-8"))
    assert freeze["status"] == "confirmed_CNN_replacement_only"
    for name, sha in freeze["files"].items():
        assert file_hash(REPO/name) == sha, "Frozen confirmed-panel input changed: "+name
    return len(freeze["files"])


def load_panel(panel):
    root = REPO/"experiments/results"/ROOTS[panel]
    field = "comparison_id" if panel == "resnet14" else "method"
    runs = old.read(root/"confirmation_runs.csv")
    history = old.read(root/"confirmation_history.csv")
    horizon = PANELS[panel][2]
    stride = 50 if panel == "fmnist_mlp" else 60
    assert len(runs) == 50 and len(history) == 1550
    indexed, curves, hits = {}, {}, {}
    for method in METHODS:
        rows = sorted([r for r in runs if r[field] == method], key=lambda r:int(r["partition_seed"]))
        assert [int(r["partition_seed"]) for r in rows] == list(SEEDS[panel])
        indexed[method], curves[method] = rows, []
        for row in rows:
            seed = int(row["partition_seed"])
            assert int(row["rounds"]) == horizon and int(row["train_seed"]) == seed+90000
            assert row["variant"] == old.VARIANTS[method]
            assert int(row["uplink_bits"])+int(row["unicast_downlink_bits"]) == int(row["unicast_total_bits"])
            curve = sorted([x for x in history if x[field] == method and int(x["partition_seed"]) == seed], key=lambda x:int(x["round"]))
            assert [int(x["round"]) for x in curve] == [1]+list(range(stride,horizon+1,stride))
            assert curve[-1]["model_sha256"] == row["model_sha256"]
            for metric, last in (("test_accuracy","final_test_accuracy"),("test_ce","final_test_ce"),("unicast_total_bits","unicast_total_bits")):
                assert np.isclose(float(curve[-1][metric]),float(row[last]),rtol=1e-12)
            assert np.all(np.diff([int(x["unicast_total_bits"]) for x in curve]) >= 0)
            curves[method].append(curve)
            for target in [x/100 for x in PANELS[panel][3]]:
                hits[method,seed,target] = next((x for x in curve if float(x["test_accuracy"]) >= target),None)
    return indexed, curves, hits


def validate_originals(endpoints, effects, targets):
    for name, rebuilt, keys in (("endpoints",endpoints,("panel","method")),
            ("endpoint_effects",effects,("panel","reference","metric")),
            ("targets",targets,("panel","reference","target_percent"))):
        for prior in old.read(PAPER/f"evidence/three_architecture_{name}.csv"):
            if prior["panel"] == "compact_cnn":
                continue
            row = next(x for x in rebuilt if all(str(x[k]) == prior[k] for k in keys))
            for k,v in prior.items():
                if k not in keys and v != "":
                    assert np.isclose(float(row[k]),float(v),rtol=1e-9,atol=1e-8),(name,k)
    # CNN summaries were independently audited from all raw stage CSVs.
    root = REPO/"experiments/results/cifar10_cnn_calibrated_v1"
    for prior in old.read(root/"endpoint_summary.csv"):
        row = next(x for x in endpoints if x["panel"] == "compact_cnn" and x["method"] == prior["method"])
        for k,v in row.items():
            if k.endswith(("_mean","_std")):
                assert np.isclose(v,float(prior[k]),rtol=1e-10,atol=1e-8),k


def late_targets():
    runs,curves,_ = load_panel("resnet14")
    result,coverage = [],[]
    for level in (70,72,75):
        hits = {m:[next((r for r in c if float(r["test_accuracy"]) >= level/100),None) for c in curves[m]] for m in METHODS}
        for m in METHODS:
            coverage.append(dict(panel="resnet14",analysis="post_hoc",method=m,target_percent=level,
                reached=sum(x is not None for x in hits[m]),n_total=10))
            if m == "event":
                continue
            pairs = [(a,b) for a,b in zip(hits["event"],hits[m]) if a is not None and b is not None]
            e,l,h = paired([int(a["unicast_total_bits"]) for a,b in pairs], [int(b["unicast_total_bits"]) for a,b in pairs],True) if len(pairs)>=2 else (None,None,None)
            result.append(dict(panel="resnet14",analysis="post_hoc",reference=m,target_percent=level,
                event_reached=sum(x is not None for x in hits["event"]),reference_reached=sum(x is not None for x in hits[m]),
                common_hits=len(pairs),saving_percent=100*(1-e) if e else "",
                saving_ci95_low=100*(1-h) if h else "",saving_ci95_high=100*(1-l) if l else ""))
    return result,coverage


def green(x):
    return "\\readerRev{"+str(x)+"}"


def tables(endpoints, targets):
    result = [r"% Generated by build_confirmed_panel.py; do not edit.",
        r"\begin{table*}[t]\centering\footnotesize",
        r"\caption{\readerRev{Final predictive performance and bidirectional unicast traffic over ten paired seeds. CIFAR-10 runs use 1,800 rounds; Fashion-MNIST runs use 1,500. Accuracy and test CE are mean $\pm$ sample SD; traffic is mean Gbit. Downlink includes initial model distribution and round requests. Bold marks the best mean in each comparison.}}",
        r"\label{tab:calibrated-core}", r"\setlength{\tabcolsep}{6pt}",
        r"\begin{tabular}{lrrrrr}\toprule",
        " & ".join(map(green,["Method",r"Accuracy [\%]","Test CE","Uplink","Downlink","Total"]))+r" \\\midrule"]
    for panel,(title,dataset,_,_) in PANELS.items():
        result.append(r"\multicolumn{6}{l}{"+green(dataset+" / "+title)+r"} \\")
        rows = [r for r in endpoints if r["panel"] == panel]
        for row in rows:
            cells=[TEX[row["method"]]]
            for metric,scale,fmt in (("final_test_accuracy",100,".2f"),("final_test_ce",1,".3f")):
                s=f"{scale*row[metric+'_mean']:{fmt}}\\pm{scale*row[metric+'_std']:{fmt}}"
                best=(max if metric=="final_test_accuracy" else min)(r[metric+"_mean"] for r in rows)
                cells.append("$"+(r"\mathbf{"+s+"}" if row[metric+"_mean"]==best else s)+"$")
            for metric in ("uplink_bits","unicast_downlink_bits","unicast_total_bits"):
                s=f"{row[metric+'_mean']/1e9:.3f}"
                if metric == "unicast_total_bits" and row[metric+"_mean"] == min(r[metric+"_mean"] for r in rows):
                    s=r"$\mathbf{"+s+"}$"
                cells.append(s)
            result.append(" & ".join(map(green,cells))+r" \\")
        result.append(r"\midrule")
    result[-1]=r"\bottomrule"
    result += [r"\end{tabular}",r"\end{table*}"]
    target=[r"% Generated by build_confirmed_panel.py; do not edit.",r"\begin{table}[t]\centering\footnotesize",
        r"\caption{\readerRev{Event-FedAvg's unicast saving at the specified accuracy targets (descriptive 95\% intervals). Negative values mean more traffic for Event. $n$ counts pairs reaching the target with both methods.}}",
        r"\label{tab:calibrated-targets}",r"\setlength{\tabcolsep}{3pt}",r"\begin{tabular}{lrr}\toprule",
        " & ".join(map(green,["Reference",r"Saving [\%] (95\% CI)","$n$"]))+r" \\\midrule"]
    for panel,(title,dataset,_,levels) in PANELS.items():
        target.append(r"\multicolumn{3}{l}{"+green(f"{dataset} / {title}, {levels[1]}\\% accuracy")+r"} \\")
        for x in targets:
            if x["panel"] == panel and x["target_percent"] == levels[1]:
                s=f"{x['saving_percent']:.1f} [{x['saving_ci95_low']:.1f}, {x['saving_ci95_high']:.1f}]"
                target.append(" & ".join(map(green,[TEX[x["reference"]],s,x["common_hits"]]))+r" \\")
        target.append(r"\midrule")
    target.append(r"\multicolumn{3}{l}{"+green("Post-hoc CIFAR-10 / ResNet-14 versus STC")+r"} \\")
    late,_=late_targets()
    for x in late:
        if x["reference"] == "stc":
            s=f"{x['saving_percent']:.1f} [{x['saving_ci95_low']:.1f}, {x['saving_ci95_high']:.1f}]"
            target.append(" & ".join(map(green,[f"{x['target_percent']}\\% accuracy",s,x["common_hits"]]))+r" \\")
    target += [r"\bottomrule\end{tabular}",r"\end{table}"]
    return {"generated/confirmed_panel_results.tex":("\n".join(result)+"\n").encode(),
            "generated/confirmed_panel_targets.tex":("\n".join(target)+"\n").encode()}

def products():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7,
        "axes.labelsize": 7, "axes.titlesize": 8, "pdf.fonttype": 42,
        "ps.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    trajectories, axes = plt.subplots(1, 3, figsize=(7.08, 2.65))
    ratios, ratio_axes = plt.subplots(1, 3, figsize=(7.08, 2.65), sharey=True)
    endpoints, effects, target_rows, histories, coverage = [], [], [], [], []
    for ax, ratio_ax, (panel, (title, dataset, horizon, levels)) in zip(axes, ratio_axes, PANELS.items()):
        runs, curves, hits = load_panel(panel)
        for method in METHODS:
            rows = runs[method]
            endpoint = dict(panel=panel, method=method, rounds=horizon, n=10)
            for metric in ("final_test_accuracy", "final_test_ce", "uplink_bits", "unicast_downlink_bits", "unicast_total_bits", "broadcast_total_bits"):
                values = np.array([float(r[metric]) for r in rows])
                endpoint[metric+"_mean"] = float(values.mean())
                endpoint[metric+"_std"] = float(values.std(ddof=1))
            endpoints.append(endpoint)
            x = np.array([[float(r["unicast_total_bits"])/1e9 for r in c] for c in curves[method]])
            y = np.array([[100*float(r["test_accuracy"]) for r in c] for c in curves[method]])
            ax.plot(x.mean(axis=0), y.mean(axis=0), color=old.COLORS[method], ls=old.STYLES[method],
                    lw=1.8 if method == "event" else 1.0, marker=old.MARKERS[method], markevery=5,
                    ms=4.5 if method == "event" else 2.6, zorder=6 if method == "event" else 3)
            ax.fill_between(x.mean(axis=0), y.mean(axis=0)-y.std(axis=0, ddof=1),
                            y.mean(axis=0)+y.std(axis=0, ddof=1), color=old.COLORS[method], alpha=.08)
            for j, r in enumerate(curves[method][0]):
                histories.append(dict(panel=panel, method=method, round=int(r["round"]),
                    mean_unicast_Gbit=float(x[:, j].mean()), mean_test_accuracy_percent=float(y[:, j].mean()),
                    sd_test_accuracy_percent=float(y[:, j].std(ddof=1))))
            for level in levels:
                target = level / 100
                reached = [hits[method, int(r["partition_seed"]), target] for r in rows]
                coverage.append(dict(panel=panel, method=method, target_percent=level,
                    reached=sum(r is not None for r in reached), n_total=10,
                    final_at_or_above=sum(float(r["final_test_accuracy"]) >= target for r in rows),
                    missed_seeds=";".join(str(r["partition_seed"]) for r, h in zip(rows, reached) if h is None)))
            if method == "event":
                continue
            for metric, source, scale, log in (("accuracy_difference_pp", "final_test_accuracy", 100, False),
                    ("ce_difference", "final_test_ce", 1, False), ("unicast_ratio", "unicast_total_bits", 1, True)):
                a, b = [scale*float(r[source]) for r in runs["event"]], [scale*float(r[source]) for r in rows]
                estimate, low, high = paired(a, b, log)
                effects.append(dict(panel=panel, reference=method, metric=metric, n=10, estimate=estimate,
                    ci95_low=low, ci95_high=high, paired_cost_wins=sum(v < w for v, w in zip(a, b)) if log else ""))
            for ti, level in enumerate(levels):
                target = level/100
                pairs = [(hits["event", int(r["partition_seed"]), target], hits[method, int(r["partition_seed"]), target]) for r in rows]
                common = [(a, b) for a, b in pairs if a is not None and b is not None]
                estimate, low, high = paired([float(a["unicast_total_bits"]) for a, b in common],
                                             [float(b["unicast_total_bits"]) for a, b in common], True)
                target_rows.append(dict(panel=panel, reference=method, target_percent=level,
                    event_reached=sum(a is not None for a, b in pairs), reference_reached=sum(b is not None for a, b in pairs),
                    common_hits=len(common), cost_wins=sum(float(a["unicast_total_bits"]) < float(b["unicast_total_bits"]) for a, b in common),
                    ratio=estimate, ratio_ci95_low=low, ratio_ci95_high=high,
                    saving_percent=100*(1-estimate), saving_ci95_low=100*(1-high), saving_ci95_high=100*(1-low),
                    earlier=sum(int(a["round"]) < int(b["round"]) for a, b in common),
                    same=sum(int(a["round"]) == int(b["round"]) for a, b in common),
                    later=sum(int(a["round"]) > int(b["round"]) for a, b in common)))
                ratio_ax.errorbar(list(METHODS[1:]).index(method)+(ti-1)*.2, estimate,
                    yerr=[[estimate-low], [high-estimate]], marker=("o", "s", "^")[ti],
                    ms=3.5, capsize=2, color=("#0072B2", "#D55E00", "#009E73")[ti], lw=1)
                if len(common) != 10:
                    ratio_ax.annotate(f"n={len(common)}",(list(METHODS[1:]).index(method)+(ti-1)*.2,high),
                        xytext=(0,4),textcoords="offset points",ha="center",fontsize=5.5)
        title = f"{title}\n{dataset}"
        ax.set(title=title, xlabel="Total unicast [Gbit]", xscale="log",
               ylim=(9, 62) if panel == "compact_cnn" else (9, 81) if panel == "resnet14" else (9, 91))
        ax.grid(alpha=.2)
        ratio_ax.set(title=title, yscale="log", ylim=(.006, 1.7))
        ratio_ax.set_xticks(range(4), [SHORT[m] for m in METHODS[1:]], rotation=20, ha="right")
        ratio_ax.axhline(1, ls="--", color=".35", lw=.8)
        ratio_ax.grid(axis="y", alpha=.2)
        ratio_ax.legend(handles=[Line2D([], [], color=c, marker=m, ms=3, label=f"{t}%")
            for t, c, m in zip(levels, ("#0072B2", "#D55E00", "#009E73"), ("o", "s", "^"))],
            loc="lower center", bbox_to_anchor=(.5, 1.20), ncol=3, frameon=False,
            fontsize=6.2, handlelength=1.0, columnspacing=.7, handletextpad=.3)
    axes[0].set_ylabel("Test accuracy [%]")
    ratio_axes[0].set_ylabel("Event / reference traffic")
    trajectories.legend(handles=[Line2D([], [], color=old.COLORS[m], ls=old.STYLES[m], marker=old.MARKERS[m],
        label=LABELS[m], ms=4) for m in METHODS], loc="upper center", ncol=5, frameon=False,
        bbox_to_anchor=(.51, 1.02), fontsize=7)
    trajectories.tight_layout(rect=(0, 0, 1, .89), w_pad=.8)
    ratios.tight_layout(rect=(0, 0, 1, .92), w_pad=.7)
    validate_originals(endpoints, effects, target_rows)
    output = {"figures/confirmed_panel_trajectories.pdf": old.pdf_bytes(trajectories),
              "figures/confirmed_panel_target_ratios.pdf": old.pdf_bytes(ratios)}
    output.update({f"evidence/confirmed_panel_{name}.csv": old.csv_bytes(rows)
        for name, rows in (("endpoints", endpoints), ("endpoint_effects", effects),
                          ("targets", target_rows), ("history", histories), ("coverage", coverage))})
    late, late_coverage = late_targets()
    output["evidence/confirmed_panel_late_targets.csv"] = old.csv_bytes(late)
    output["evidence/confirmed_panel_late_coverage.csv"] = old.csv_bytes(late_coverage)
    output.update(tables(endpoints, target_rows))
    return output

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    n=check_freeze()
    built=products()
    for name,content in built.items():
        path=PAPER/name
        if args.check:
            assert path.exists() and path.read_bytes()==content,"Stale confirmed-panel product: "+name
        else:
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(content)
    print(f"{'Validated' if args.check else 'Rebuilt'} {len(built)} products from {n} pinned inputs; 150 outcomes; no training.")

if __name__ == "__main__":
    main()
