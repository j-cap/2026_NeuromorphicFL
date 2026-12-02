# Confirmed three-architecture manuscript comparison

The CNN comparison now uses the completed common-budget calibration and ten
fresh confirmation pairs from `cifar10_cnn_calibrated_v1`. ResNet-14 and
Fashion-MNIST MLP results are unchanged. Earlier builders, frozen inputs, and
historical result files remain intact.

Rebuild the two vector figures, endpoint/target tables, and numerical evidence:

```bat
python paper\ijcnn2027\build_confirmed_panel.py
python paper\ijcnn2027\build_confirmed_panel.py --check
git add paper/ijcnn2027/figures/confirmed_panel_trajectories.pdf paper/ijcnn2027/figures/confirmed_panel_target_ratios.pdf paper/ijcnn2027/generated/confirmed_panel_results.tex paper/ijcnn2027/generated/confirmed_panel_targets.tex paper/ijcnn2027/evidence/confirmed_panel_*.csv
git commit -m "Rebuild confirmed three-architecture manuscript products"
git push origin main
```

No images are loaded and no model is trained. The builder checks fourteen
pinned inputs, independently reconstructs all 150 endpoints and saved target
crossings, and reconciles every retained ResNet/MLP estimate with the earlier
three-architecture products. The CNN endpoint estimates are reconciled with
its separately audited confirmation summaries. Post-hoc ResNet targets remain
identified separately from the specified targets. Figure annotations and the
target table expose smaller paired-attainment counts.

`--check` requires identical generated files, including PDFs, in the same
plotting environment. A different Matplotlib/font version can change PDF bytes;
the input pins and numerical cross-checks still run before file comparison.

The manuscript source in `j-cap/2026_NeuromorphicFL_Paper` is the Overleaf source.
Its main/supplement files and new products are mirrored here. New manuscript
text and generated numerical tables use the green `readerRev`/`readerColor`
revision style.

The scientific emphasis is bidirectional **unicast cost to specified predictive
accuracy**, accompanied by fixed-round predictive endpoints. CNN savings
against STC at 50% accuracy are 34.5% [27.7, 40.7]; final CNN cost differences
against STC are unresolved. Ström-style pulses have higher final CNN accuracy,
and are cheaper at the MLP's 85% target. Later ResNet target comparisons against
STC remain unresolved. These findings do not establish a universal convergence
rate advantage or a globally optimal communication–quality frontier.

The earlier-setting participation results and historical operator/alignment
audits are retained in the supplement. They are separate from the new CNN
configuration table. The main draft marks the matched participation rerun as
pending; it can be restored as a main robustness result once the new campaign
is complete and audited. See `experiments/CONFIRMED_PARTICIPATION.md`.
