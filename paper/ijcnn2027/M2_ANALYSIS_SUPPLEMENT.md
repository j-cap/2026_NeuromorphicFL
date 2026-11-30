# M2: concise encoder properties and a separate analysis document

This 2026-11-30 revision uses research base a5d6a12a1f06a4357986a165639a459648945aaa
and paper base eeeababc0eb7719a7c27af2b78eb54b7d02223bd. No training, tuning,
original experiment output, frozen training implementation or generated numeric cell changes.

## Main paper

The abstract and contribution statement retain the pathwise encoder-state,
coordinate-event and serialized-uplink bounds. The shorter Encoder Properties
section states these bounds and gives their reset-block/explicit-index proof.
It includes a quadratic example showing that fixed leakage and thresholding can
leave a nonzero gradient silent. The example establishes a possible limitation;
it does not quantify the predictive error of the experiments.

The conditional gradient-norm theorem is removed from the headline claims.
The supporting alignment discussion keeps the direct empirical observation:
positive first-order alignment need not produce an objective decrease. Its
complete protocol, table and diagnostic definitions are in the separate document.
The main operator ablation and its traffic-matched threshold selection remain.
All calibrated comparison panels, accounting rules and target qualifications
are preserved, including the M1 late-quality ResNet checks.

## Separate supplementary document

Compile supplement.tex independently from the same directory as main.tex.
It is self-contained and anonymous, with operator notation, all existing
mathematical statements/proofs and the full historical alignment audit.

- supplementary/extended_analysis.tex preserves the entire reviewed analysis
  body. Its sole substitution changes the results cross-reference to the
  supplement's own audit section.
- supplementary/alignment_audit.tex preserves the reviewed alignment discussion.
- Trailing blank lines are omitted from the included files and restored when
  comparing their original reviewed checksums; mathematical text is unchanged.
- The wrapper explicitly states the smooth-objective and expected-alignment
  assumptions, uncontrolled defect and ReLU applicability limit, and supplies
  the full fixed-threshold counterexample.
- The original generated alignment table is included through its existing
  M1/M3 fragment. Its numeric cells and source freeze are unchanged.

evidence/analysis_supplement_contract.json records the reviewed body/discussion
checksums. check_theory_contract.py verifies their preservation, the new
document placement and the original implementation/algebra correspondence.
The claim checker follows supporting claims into their new document while
retaining the numerical comparisons in the main paper. The anonymous archive
ships both documents and their included source files. Full reproduction and
the existing manuscript CI compile/check both PDFs. A stale six-page CI test
is aligned with the already documented ten-page main-paper contract.

## Revision color

M2 additions and rewritten passages are crimson, RGB 160,25,55, through
analysisColor/analysisRev. Earlier purple, blue, orange and green markup remains.
For clean copies, empty analysisColor, qualityAuditColor, coreColor, mlpColor
and participationColor in both main.tex and supplement.tex.

## Compile and synchronize

The sources and marked review PDFs are already prepared. No experiment or
figure regeneration is required. In the Windows paper checkout, with a local
LaTeX installation:

```bat
cd C:\Users\WeberJ\2026_NeuromorphicFL_Paper
git pull --ff-only
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex supplement.tex
git add main.tex supplement.tex supplementary/extended_analysis.tex supplementary/alignment_audit.tex M2_ANALYSIS_SUPPLEMENT.md
git diff --cached --check
git commit -m "Update manuscript and supplementary analysis"
git push origin main
```

An identical rebuild creates no source changes to commit. In Overleaf, keep
main.tex as the primary document; choose supplement.tex as the main document
when exporting the supplementary PDF, then switch back.

The research checkout's full validation command is
`python paper/ijcnn2027/reproduce.py --compile`. It uses committed numerical
outputs and requires a local LaTeX installation. New edits to either document
must be copied deliberately to the other checkout; rebuilding tables alone
does not replace manuscript source.
