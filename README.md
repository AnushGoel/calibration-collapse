# calibration-collapse

### Robustness Limits of Low-Resolution Detection of AI-Generated Images

An interactive study of what happens to an AI-image detector **after** the
validation set — when the images it is asked to judge have been through JPEG
compression, downscaling, blur or noise, the way images on the internet always
have been.

> **A detector calibrated to flag 1% of authentic images flags 34% of them after
> a 1/8 downscale.** Clean-set accuracy is 95.5%. Nothing about that number
> predicts the failure.

AAI 6640 · Applied Deep Learning · Northeastern University · Anush Goel

![The cost of a threshold](docs/screenshot-overview.png)

---

## The finding in one paragraph

A detector is not deployed as an accuracy figure. It is deployed as a **decision
threshold**, chosen so that false accusations stay inside a budget an
organisation can live with — say, 1% of authentic images wrongly flagged. On
clean CIFAKE test images the threshold that holds that budget is τ = 0.897.
Hold that threshold fixed and apply the ordinary image processing every real
photo has already been through, and the false-accusation rate goes to 2.1% on a
routine ½ downscale and to 34% at 1/8. The detector did not become less
accurate in a way an accuracy table would show; it became **miscalibrated**, and
the miscalibration is invisible to every number normally reported with a model.

Three architectures were trained and measured against the same 14 degradation
conditions. The 102K-parameter CNN built for this task and the 86M-parameter
pretrained ViT **change places** depending on the severity: below a measured
crossover at σ ≈ 0.020 the transformer is ahead; above it the small CNN
degrades more gracefully. The app lets you find that crossover yourself.

## What is in the app

Six pages, all driven by stored per-image probabilities. On the live detector
page the 102K CNN also runs on the images themselves, in pure numpy — the
gallery's and yours — with the trained ViT's own recorded answers beside it.

| Page | What it answers |
|---|---|
| **The cost of a threshold** | Pick a false-accusation budget; watch which conditions break it. |
| **Model comparison** | Three architectures, Wilson intervals, confusion at two thresholds, ROC and PR. |
| **Degradation** | Δ-accuracy against severity per family; the architecture crossover; architecture vs. pretraining. |
| **Calibration** | Reliability diagrams per condition and the confidence−accuracy gap across severity. |
| **Live detector** | 256 held-out images at 14 conditions: the CNN live beside the trained ViT's recorded answers. Or upload your own image for a verdict — *AI-generated* or *Real image* — beside the 32×32 the model actually judged. |
| **Methods & results** | The six hypotheses as registered before the runs, the full sweep, contrasts, and how every number on screen is computed. |

![The live detector](docs/screenshot-live-detector.png)

*The live detector: one held-out image at all 14 conditions, scored live by the
102,017-parameter CNN in numpy, beside the trained ViT's recorded answers.*

![Degradation](docs/screenshot-degradation.png)

*Degradation: Δ-accuracy against severity, with the architecture crossover below.*

## Run it

```bash
git clone https://github.com/<user>/calibration-collapse.git
cd calibration-collapse
pip install -r requirements.txt
streamlit run app.py
```

Python 3.11+. No GPU, no PyTorch, no Google Drive, nothing to download: the
analysis pages read `data/` and the CNN ships in `models/`. Measured peak RSS
with every page's data resident is **190 MB**, well inside the 690 MB Streamlit
Community Cloud guarantees an app.

### Deploy to Streamlit Community Cloud

Point it at this repository, main file `app.py`. The pinned requirements and
`.streamlit/config.toml` are the whole configuration; nothing else is needed.

Navigation is declared explicitly with `st.navigation` rather than left to
`pages/` auto-discovery, so the sidebar carries real page titles, icons and the
two sections — *Findings* and *Record* — instead of filenames. Each view is
still a complete standalone script, which is what lets the test suite render
them one at a time.

### Optional: ResNet-18 and the ViT on uploads

The app is complete without this. Judging a *new* image needs a model's trained
weights, and the ResNet-18 and ViT weights stayed on Drive with the Colab runs —
so uploads are judged by the CNN, and the ViT appears through its recorded
answers. To run all three on uploads, export ResNet-18 (43 MB) and ViT-Base/16
(84 MB as int8, 327 MB as fp32) once from the checkpoints. With an int8 ViT the
app then needs about 440 MB; with fp32, about 960 MB, which Community Cloud runs
only while it has headroom above its 690 MB guarantee.

1. **Export, in Colab**, with Drive holding `aai6640/weights/` and `aai6640/cache/`:

   ```python
   !pip -q install onnx onnxruntime onnxscript
   !wget -q https://raw.githubusercontent.com/<user>/calibration-collapse/main/tools/export_models.py
   !python export_models.py
   ```

   It writes `resnet18.onnx`, `vit_base16.onnx` and `onnx_manifest.json` to
   `MyDrive/aai6640/export/`, and writes nothing unless each checkpoint loads
   strictly, PyTorch reproduces the recorded test accuracy (0.9809 / 0.9883),
   and the ONNX graph reproduces PyTorch. The ViT is stored as int8 only if at
   most 0.5% of the whole test set lies close enough to either threshold for
   int8's logit error (99th percentile) to change its decision; otherwise it
   stays fp32. About 15 minutes on a GPU runtime, most of it ONNX checks on CPU.
2. **Commit the manifest** — copy `onnx_manifest.json` into `models/` and push.
3. **Attach the weights to a release** — Releases → *Draft a new release* →
   tag `models-v1` → drag in the two `.onnx` files → *Publish*.

On first visit the app downloads each file once, checks it against the SHA-256
in the manifest and caches it; a file that does not match is refused, never run.
Until then the page runs on the CNN and says which models are missing. To host
the files elsewhere, set `model_url` in `.streamlit/secrets.toml` or the
`CC_MODEL_URL` environment variable.

Every model takes the same input — `(N, 3, 32, 32)` float32 in [0, 1], a CIFAKE
image / 255 — because each backbone's own upsample and normalisation are baked
into its graph. The app cannot pair ImageNet statistics with the ViT by mistake.

## Repository layout

```
app.py                      entry point: page config + st.navigation
views/
  overview.py               the threshold-budget argument (default page)
  model_comparison.py       three architectures side by side
  degradation.py            Δ(s) per family, the crossover, architecture vs. pretraining
  calibration.py            reliability diagrams and the confidence−accuracy gap
  live_detector.py          the CNN live + the ViT's recorded answers; uploads
  methods.py                the hypothesis ledger and the full record
lib/
  theme.py                  design tokens, the validated palette, composite encoding
  charts.py                 Plotly builders that enforce the chart rules
  metrics.py                every metric, recomputed from probabilities
  model.py                  BaselineCNN forward pass in numpy (im2col)
  detectors.py              the three models behind one contract; download + SHA-256 check
  preprocess.py             upload -> 32x32: EXIF, transparency, centre crop, LANCZOS
  data.py                   cached loaders; documents exactly what is on disk
data/
  stage2_predictions.npz    per-image probabilities, 6 CNN variants × 14 conditions
  stage3_predictions.npz    per-image probabilities, ViT, 3 interpolation modes
  stage4_results.json       the final submitted run: 3 models, sweep, disentangle
  stage3_subset_index.npy   which 5,000 test images Stage 3 swept (recovered, see below)
  gallery.npz               256 held-out test images at all 14 conditions
  manifest.json             the full experiment record from training
  sweep.csv, contrasts.csv  the hypothesis ledger
models/baseline_cnn.npz     102,017 weights, extracted from the .pt checkpoint
models/onnx_manifest.json   hashes and checks for the exported transfer models
tools/export_models.py      checkpoints on Drive -> verified ONNX files (run in Colab)
assets/                     the figures the training notebooks produced
docs/                       the screenshots in this README
notebooks/Stage4_Final.ipynb   the executed submission notebook (all outputs)
tests/test_app.py           renders every view, checks the reported numbers
tests/test_detectors.py     preprocessing, the model registry, deployed-weight parity
```

## How the numbers are computed

Nothing on screen is typed in. The app stores **per-image probabilities** and
recomputes everything from them, so moving the threshold slider moves every
derived figure with it:

- **Accuracy, precision, recall, FPR** — from the confusion matrix at the
  current τ, not from a stored summary.
- **Confidence intervals** — Wilson score, which does not collapse at the
  boundary the way the normal approximation does when FPR is near zero.
- **ROC / PR / AUC** — swept directly over the sorted probabilities.
- **ECE** — 15 equal-width bins, Guo et al. (2017).
- **Live predictions** — the CNN's convolutions as im2col matrix multiplies in
  numpy; ResNet-18 and ViT-Base/16 through ONNX Runtime, preprocessing included.
- **The ViT in the gallery** — its own answers from the Stage 3 run, not a
  re-run. Stage 3 stored the answers for 5,000 swept images without their
  indices; regenerating its seeded permutation (`torch.randperm(20000)`, seed
  2026) recovers them exactly — all 5,000 labels match, and every clean
  probability equals the full-test-set run. 68 of the 256 gallery images are
  among them, so for those the CNN and the ViT can be compared version by version.
- **Uploads** — EXIF-rotated, flattened on white, centre-cropped and reduced to
  32×32 with LANCZOS, averaged with a mirrored copy. The reduction matters more
  than anything else here: the gallery's own AI images, arriving at 512 px, stay
  detectable 75% of the time through LANCZOS and 46% through bilinear, against
  96% at their native 32×32. The page measures this live and the tests pin it.

No scikit-learn, no SciPy. The implementations are in `lib/metrics.py`, about
100 lines, and every one is checked in the test suite against the figure the
report states.

**ResNet-18 has no stored probability vectors** — only its recorded metrics.
Its bars appear in the comparison page and it is absent from the interactive
threshold controls there; `lib/data.py` says so rather than failing quietly. On
the live detector it runs on the images themselves once deployed.

## Verification

```bash
pytest -q          # 50 tests; 6 checks for the optional ONNX models skip until exported
```

The suite is not a formality. It asserts:

- every view renders with no exception and no deprecation warning, both
  standalone and through `st.navigation`;
- every widget state renders — budgets, thresholds, empty selections, each model;
- **the accuracies on screen still equal the ones in the report** (0.9548 /
  0.9809 / 0.9883) — a refactor that changes a number fails CI;
- the metric implementations reproduce Stage 1 (AUC 0.9917, ECE 0.0122, FPR
  0.0087 and recall 0.8350 at the deployed threshold);
- **the numpy CNN reproduces the trained PyTorch model** — max |Δp| < 1e-5
  against the stored probabilities, 100% prediction agreement;
- colour follows the entity, not its rank: filtering the chart does not repaint
  the surviving series;
- an upload already at 32×32 reaches the model bit-for-bit unchanged; transparent,
  rotated and non-square images are flattened, turned and cropped correctly;
- the recovered Stage 3 subset matches all 5,000 labels and every clean
  probability, and every recorded ViT value on screen is read from it;
- a model file that does not match its manifest is refused, and a tampered
  download is discarded rather than cached;
- **once exported, the deployed ViT reproduces the Stage 3 run's own
  probabilities**, both transfer models reproduce Stage 4's test accuracy, and
  each deployed file reproduces PyTorch on the gallery.

CI runs the same suite on every push.

## On the charts

The palette was not chosen by eye. Six distinct hues failed a colour-vision
check (adjacent ΔE 4.4 in light mode, 0.4 in dark — the last pair being
indistinguishable to a deuteranope), so the app uses **composite encoding**
instead: hue carries the *architecture family*, and dash pattern, marker symbol
and fill texture carry the variant inside it. The three family hues pass
all-pairs at ΔE 12.6 (light) and 12.8 (dark) under simulated colour-vision
deficiency.

The consequences are visible throughout: the ensemble is the same blue as the
seed-2026 CNN but dashed and striped; every chart has a **table view** beneath
it so no reading depends on colour; accuracy and loss are never put on one
dual-axis chart; series are labelled at their ends rather than numbered at every
point.

## Data and provenance

CIFAKE — Bird & Lotfi (2023), *CIFAKE: Image Classification and Explainable
Identification of AI-Generated Synthetic Images*, arXiv:2303.14126, MIT licence.
120,000 32×32 RGB images, balanced; the REAL half is CIFAR-10, the FAKE half is
Stable Diffusion 1.4. Label convention throughout: **y = 1 is SYNTHETIC**.

Pretrained backbones: `microsoft/resnet-18` and
`google/vit-base-patch16-224-in21k`, both from Hugging Face.

The images in `data/gallery.npz` are 256 CIFAKE test images redistributed under
the same MIT licence; the training set is not included and is not needed.

## Limitations

The honest boundaries of the claim, stated the same way in the app:

- One dataset, one generator. CIFAKE's synthetic half is Stable Diffusion 1.4.
  Nothing here establishes that a detector trained on a 2026 generator behaves
  the same way.
- 32×32. The degradation ladder is severe at this resolution in a way it would
  not be at 512×512 — a ½ downscale here costs information a full-size image can
  spare.
- The degradations are synthetic and applied in a fixed order. Real images
  accumulate them in unknown sequence, with re-encoding at each step.
- ResNet-18 and ViT were fine-tuned for 2 epochs against the CNN's 18. The
  comparison is of *practical* transfer budgets, not of ceilings.
- The crossover (σ ≈ 0.020, R² = 0.50) is fitted on 10 Gaussian-noise points.
  It is a measured tendency, not a law.

## Citation

```bibtex
@misc{goel2026calibration,
  author = {Goel, Anush},
  title  = {Robustness Limits of Low-Resolution Detection of AI-Generated Images},
  year   = {2026},
  note   = {AAI 6640, Applied Deep Learning, Northeastern University}
}
```

## Licence

MIT — see `LICENSE`. CIFAKE and both pretrained backbones carry their own
licences, named above.
