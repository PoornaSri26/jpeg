# Model card — JPEG steganalysis detector (project 4)

## Intended use
Research detector that scores a JPEG image for a hidden payload and reports which of three
embedding algorithms it most resembles. Intended for benchmark work on ALASKA2/LSSD and for
studying cover-source mismatch and low-false-alarm operating points.

## Not intended for
- Screening arbitrary images from unknown pipelines, cameras or apps: the model was fitted to
  a specific JPEG regime and its performance on another pipeline is an open research problem,
  not an assumption.
- Detecting LSB tools, spread-spectrum tools, deep-learning stego or diffusion-based stego.
  None of those were trained on or evaluated.
- Any accusation. A score is not proof of a payload; the image itself must be examined with
  the embedding-specific detector.

## Training data
Shipped default: procedurally generated covers with three synthetic embedders (`juniward`-,
`mipod`- and `uerd`-style coefficient selection) at QF 75/90/95 and ~0.4 bpnzac — a harness
only. Real use: the ALASKA2 release (75,000 covers plus stego for J-UNIWARD, J-MiPOD, UERD),
optionally LSSD for the wild-image regime.

## Architecture
High-pass (SRM-like) initialised stem, no pooling or stride in the first stage, Mish
activations, two heads: cover/stego and embedder identity. Coefficients are consumed as
**non-rounded** IDCT pixels; no resizing anywhere.

## Metrics
AUC, pAUC over FAR ≤ 5% (normalised: 0 = chance, 1 = perfect), P_MD at 5% FAR, per-algorithm,
per-QF and per-payload-bin tables, plus an operating-point table and a scores CSV for audit.
ALASKA2's official weighted AUC is **not** reimplemented here; take its weight function from
the challenge paper before claiming wAUC parity.

## Known limitations
1. **Cover-source mismatch.** Performance collapses on a different camera/development/JPEG
   pipeline. `src/mismatch.py` measures the drop on a synthetic shift; the real drop needs
   LSSD or your own captures.
2. **Payload sensitivity.** At low payload, detection approaches chance, and the per-payload
   table shows it.
3. **Known embedders only.** The algorithm head has three classes; an unseen embedder is forced
   into one of them. Report the algorithm-classification accuracy as a caveat, not a feature.
4. **Adaptation is crude.** The magnitude-quantile alignment is an approximation of TADA, which
   additionally models resizing and nonlinear processing and assumes a homogeneous target set.
5. **Metric discipline.** Low false-alarm behaviour is the forensic question; accuracy and
   full AUC hide it, which is why they are not the headline here.

## Confidence
The binary head's softmax is not calibrated; `src/eval.py` exports raw scores so thresholds can
be set on a held-out set with a stated FAR. Never quote a probability from this model without a
calibration step.

## Ethical notes
False positives waste investigative resources and can be used to justify intrusive action.
State the embedding algorithms and JPEG regime covered, the payload range tested, and the
measured cross-source drop alongside any deployment claim.
