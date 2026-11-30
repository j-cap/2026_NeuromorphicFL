# Publication overview: Figure 1

The 2026-11-30 redesign replaces the flat process strip in the main paper with
an explicit client/server protocol diagram. It changes presentation only:
the operator, experiment results, quantitative figures and theoretical scope
remain unchanged. The manuscript base is research commit
89b87cd3011b0368192369dd6cfa036a4d02463b and paper commit
fa63dcbb3bfde8f6c5f7af22bb7e8ec6c11d471d.

## What the figure communicates

- Local SGD starts from the synchronized model and supplies a local delta.
- Client weighting and learning-rate normalization occur before thresholding.
- The encoder's leaky accumulation, ternary firing and full reset are explicit.
- Dashed arrows carry the local state into and out of persistent memory.
- The server sums signed pulses before applying the separate model quantum.
- The downlink codes the aggregate with float32 fidelity corrections, or uses
  the exact ordered-pulse alternative. It introduces no new lossy operator.
- A separate model loop shows synchronization before the next round. The
  overview depicts full participation; sampling/catch-up remains in the text.

The diagram uses restrained blue/teal accents, consistent line weights and
embedded vector mathematics. The master has a 510 x 196 point canvas; body
labels are at least eight points before insertion at full manuscript width.
The revised caption is crimson, consistent with the latest manuscript markup.

## Editable source and deterministic export

The canonical editable source is figures/event_fedavg_overview.drawio. It
contains native text, rectangle and edge objects, with MathJax equations enabled.
Text is attached to its owning block, so dragging a block also moves its labels.
The drawing has no raster images. Its geometry and font sizes use publication
points; zoom in when editing it in diagrams.net.

build_protocol_overview.py reads that same XML to regenerate the vector PDF
and PNG preview. It resolves parent-relative positions, attached edge ports,
local feedback paths and typography. It checks font sizes and verifies that
rendered labels fit inside their blocks and the canvas. --check requires
byte-identical exports. It uses the existing Matplotlib environment, with no
LaTeX installation or training/data access needed for figure export.

The earlier three_architecture_protocol.pdf and historical figure builders
remain unchanged and reproducible. The main paper now includes the new PDF;
the full reproducibility driver and anonymous artifact include its master,
builder and exports. All previous scientific input freezes remain intact.

## Regenerate and commit

Windows Command Prompt, research checkout:

```bat
cd C:\Users\WeberJ\2026_NeuromorphicFL
git pull --ff-only
python paper/ijcnn2027/build_protocol_overview.py
python paper/ijcnn2027/build_protocol_overview.py --check
python paper/ijcnn2027/reproduce.py --update-manifest
git add paper/ijcnn2027/build_protocol_overview.py paper/ijcnn2027/figures/event_fedavg_overview.drawio
git add paper/ijcnn2027/reproducibility_manifest.json
git add -f paper/ijcnn2027/figures/event_fedavg_overview.pdf paper/ijcnn2027/figures/event_fedavg_overview.png
git diff --cached --check
git commit -m "Update Event-FedAvg overview figure"
git push origin main
```

The products are already generated. An identical rebuild creates no changes
to commit. After deliberate edits to the master, copy the exports to the
sibling paper checkout:

```bat
copy /Y paper\ijcnn2027\figures\event_fedavg_overview.* ..\2026_NeuromorphicFL_Paper\figures\
git -C ..\2026_NeuromorphicFL_Paper add figures/event_fedavg_overview.drawio
git -C ..\2026_NeuromorphicFL_Paper add -f figures/event_fedavg_overview.pdf figures/event_fedavg_overview.png
git -C ..\2026_NeuromorphicFL_Paper diff --cached --check
git -C ..\2026_NeuromorphicFL_Paper commit -m "Update manuscript overview figure"
git -C ..\2026_NeuromorphicFL_Paper push origin main
```

Use the same Python/Matplotlib versions as requirements-reproduction.txt for
byte-exact exports. A changed figure must receive a fresh visual check in the
compiled manuscript. The main paper's inclusion and caption are already updated.
