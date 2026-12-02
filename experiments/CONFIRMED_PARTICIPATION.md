# Participation with the confirmed CNN configurations

This campaign replaces the earlier-setting participation comparison. It uses
the CNN validation selections from `cifar10_cnn_calibrated_v1`, fixed before
these runs, and does no new tuning. Keep the two result directories separate.

Run from the **2026_NeuromorphicFL research repository**, using the same conda
environment as the CNN run:

```bat
git pull --ff-only origin main
python experiments\confirmed_participation.py verify
python experiments\confirmed_participation.py run --workers auto
git add experiments/results/confirmed_participation_v1
git commit -m "Add participation results with confirmed CNN settings"
git push origin main
```

`run` completes the validation pilot, freezes confirmation, runs confirmation,
and produces the numerical analysis and figures. It does not choose settings
or require Event to win the pilot. The synthetic verification does not download
data. `auto` uses half the logical CPU threads, capped at eight independent
processes, with one BLAS thread per worker. Use `--workers 4` or another positive
count if desired. Each worker shares read-only image arrays and keeps its own
run state. Reissue the same run command to resume interrupted runs; completed
receipts are verified and skipped. Binary checkpoints and progress files remain
local; the result-commit commands include CSVs, JSON provenance, and plots.

The campaign schedules 15 validation pilots (300 rounds) and 150 confirmation
fits (1,800 rounds). Confirmation covers all five methods, ten matched seeds,
and 50/50, 10/50, or 5/50 active clients. It retains the earlier participation
partition seeds 13100–14000, SGD seeds offset by 100000, and sampling seeds
offset by 200000. These are the same robustness seed pairs, not fresh seeds.
Within each fraction, methods share partitions, sampling, and minibatch draws.
Across fractions, equal rounds imply different amounts of local training.

| Method | Frozen CNN settings |
|---|---|
| Event-FedAvg | threshold 0.025; quantum 0.005; exponent 0.2; leak 0.999 |
| Ström-style | threshold 0.025; native gain 0.1 (FedAvg-equivalent gain 2) |
| STC | per-tensor upload/download retention 1; gain 2; both native residuals |
| EF-TopK | global retention 1%; gain 2 |
| FedAvg | gain `2*(1+r/100)**(-0.3)` |

All methods use five local steps, batch size 32, learning rate 0.05, and L2
coefficient 0.0005. Returning clients receive exact missed server frames or a
smaller exact dense checkpoint. Primary unicast charges initial distribution,
round requests, current recipient copies, catch-up, and final synchronization
of all fifty clients. Operational traffic excludes only final synchronization.
Targets remain 45%, 50%, and 55%; missing targets and numerical failures remain
visible, with no replacement seeds or selective exclusions.

## Verified STC reuse

STC's effective settings are unchanged. The runner can reuse its three pilot
fits and thirty confirmation fits, leaving twelve new pilots and 120 new
confirmation fits. Reuse is conditional, and the console reports the actual
count. Missing files or failed eligibility checks cause new STC training.

The verifier requires the original contract and source files, exact effective
STC configuration, actual local Python/NumPy/pandas/BLAS runtime, training data,
partition manifests, sampling schedules, seeds, horizons, evaluation scope,
and official-test manifest to match. It checks every original receipt and CSV
hash and validates the roundwise accounting and model fingerprints. Native
STC bytes, updates, and residuals are tested to be identical despite differences
in unused Event/Ström/TopK configuration fields.

The older and CNN runners encode the NumPy-build fingerprint differently
(raw-text SHA versus a JSON-string digest). The verifier uses the original
runner's runtime function on the current machine; unequal hash strings from
those two formats alone neither permit nor prohibit reuse.

Original evidence is never overwritten. Copied STC CSVs retain their numerical
values and explicitly identify their origin; new receipts pin the original
identities and file hashes. Subsequent reads recheck those pins. Reuse imports
completed fits, never a development checkpoint. For reproducibility, preserve
the original `calibrated_participation_v1` files in the checkout.

## Separate stages and inspection

The following commands are alternatives to the complete `run` command:

```bat
python experiments\confirmed_participation.py pilot --workers auto
git add experiments/results/confirmed_participation_v1
git commit -m "Add confirmed-setting participation validation pilot"
git push origin main
```

After the pilot:

```bat
python experiments\confirmed_participation.py confirm --workers auto
git add experiments/results/confirmed_participation_v1
git commit -m "Add confirmed-setting participation ten-seed confirmation"
git push origin main
```

Read-only status and derived analysis:

```bat
python experiments\confirmed_participation.py status
python experiments\confirmed_participation.py analyze --phase confirmation
git add experiments/results/confirmed_participation_v1
git commit -m "Refresh confirmed-setting participation analysis"
git push origin main
```

Check `confirmation_completion.json`: all 150 fits must be accounted for before
the new study replaces the earlier-setting evidence in the manuscript. This
file also reports the verified reused STC count. Endpoint comparisons are
blocked for incomplete or failed seed sets, and target comparisons expose
paired attainment counts. The first sampled target crossing is not a guarantee
that the accuracy remains above that target.
