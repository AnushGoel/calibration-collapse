#!/usr/bin/env python3
"""Export ResNet-18 and ViT-Base/16 to ONNX for the Streamlit app.

Run once in Google Colab, where the checkpoints live. A GPU runtime makes the
accuracy check take about two minutes instead of twenty.

    !pip -q install onnx onnxruntime onnxscript
    !python export_models.py            # or paste this file into a cell and run it

Reads   MyDrive/aai6640/weights/resnet18_4c7b3724.pt   Stage 4, HFConfig defaults
        MyDrive/aai6640/weights/vit_420dd1a02a.pt      Stage 3, bilinear arm
        MyDrive/aai6640/cache/base_cache.pt            the CIFAKE splits, uint8
Writes  MyDrive/aai6640/export/resnet18.onnx
                               vit_base16.onnx
                               onnx_manifest.json

Each ONNX file takes (N, 3, 32, 32) float32 in [0, 1] - a CIFAKE image / 255, the
same input as the app's numpy CNN - and returns P(AI-generated). The training-time
preprocessing is inside the graph: bilinear upsample to 224, then that backbone's
own normalisation (ViT-in21k mean = std = 0.5, i.e. 2x - 1 as Stage 3 trained it;
ResNet-18 ImageNet statistics, as Stage 4 read them from its processor).

Nothing is written unless every check passes:
  1. the checkpoint loads strictly into the architecture it was trained as;
  2. PyTorch reproduces the test accuracy Stage 4 recorded;
  3. the ONNX graph reproduces PyTorch on held-out images;
  4. the ViT is stored as int8 only if that changes almost no decisions.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

VIT_NAME = "google/vit-base-patch16-224-in21k"
RESNET_NAME = "microsoft/resnet-18"
TAU_STRICT = 0.8973
RELEASE_URL = ("https://github.com/AnushGoel/calibration-collapse/"
               "releases/download/models-v1")

MODELS = {
    # key          checkpoint                backbone      mean / std             recorded test accuracy (Stage 4)
    "resnet18": {"ckpt": "resnet18_4c7b3724.pt", "name": RESNET_NAME,
                 "mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225],
                 "recorded": {"0.5": 0.9809, "0.8973": 0.9686}, "file": "resnet18.onnx"},
    "vit_base16": {"ckpt": "vit_420dd1a02a.pt", "name": VIT_NAME,
                   "mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5],
                   "recorded": {"0.5": 0.9883, "0.8973": 0.9835}, "file": "vit_base16.onnx"},
}

# the app's 256-image gallery, as positions in the CIFAKE test split
GALLERY_INDEX = [19841, 12298, 18448, 16660, 13705, 18000, 17822, 10325, 16928, 15347, 15927, 11295, 19208, 13591, 11577, 11467, 10963, 17032, 11948, 15527, 17012, 13147, 14580, 16641, 13242, 17828, 10084, 15559, 15584, 14747, 16076, 13752, 15754, 18077, 16482, 12676, 10637, 11644, 14731, 18303, 10939, 14666, 11703, 18227, 13180, 19999, 18770, 18780, 17826, 13197, 18541, 18170, 14832, 13075, 15407, 17419, 19049, 18862, 12127, 11347, 17678, 12796, 16801, 11233, 19909, 13647, 10636, 10045, 14193, 17867, 17803, 13711, 17824, 18244, 17999, 19077, 19629, 10940, 15998, 14891, 12232, 15133, 14825, 15391, 11292, 10405, 17505, 16984, 13516, 15387, 15650, 10451, 18861, 11449, 10759, 10191, 19903, 17197, 18222, 14592, 13130, 12294, 16794, 11258, 13227, 10361, 18602, 13064, 18387, 18571, 11508, 10557, 16599, 12374, 14036, 11923, 10483, 11715, 10909, 19812, 12935, 14844, 11944, 13194, 17593, 12490, 19835, 13912, 3902, 1761, 5171, 9175, 8837, 3207, 4719, 4023, 1539, 5960, 2633, 4481, 6689, 4714, 3746, 4985, 3848, 6999, 9564, 935, 6036, 7080, 185, 4868, 8201, 6247, 3201, 1819, 3812, 7076, 6870, 8268, 8287, 4758, 1705, 373, 8100, 1643, 9782, 2821, 5787, 2274, 8478, 9025, 9878, 1566, 891, 4570, 3404, 9193, 6542, 1567, 7213, 3912, 408, 3620, 3164, 7367, 2016, 2370, 4599, 1056, 6084, 1104, 285, 776, 6862, 6413, 625, 2024, 9560, 6461, 3324, 734, 1503, 9037, 1764, 7744, 2561, 555, 9820, 6550, 3524, 682, 8037, 2012, 546, 6864, 9216, 13, 2186, 3119, 6939, 5951, 9554, 3568, 1009, 1905, 95, 973, 4038, 2991, 7094, 8766, 1196, 3930, 6152, 4401, 5763, 5740, 8366, 5919, 7613, 4286, 8791, 3559, 2891, 9840, 1392, 1813, 7171, 3957, 981, 7827, 4808, 130, 7063, 1423]
GALLERY_SHA256 = "ca8056fbcd37ecd5"      # first 16 hex of sha256 over its uint8 pixels

ACC_TOL = 0.002         # PyTorch fp32 vs the fp16-autocast evaluation that was recorded
PARITY_TOL = 2e-4       # max |dP|, ONNX fp32 vs PyTorch fp32
INT8_AGREE = 0.995      # decisions int8 must provably keep on the full test set
INT8_SANITY = 0.99      # and actually keep on the check images


def say(msg=""):
    print(msg, flush=True)


def stop(msg):
    say(f"\nSTOPPED: {msg}")
    raise SystemExit(1)


# ------------------------------------------------------------------ workspace
def find_root(arg: str | None) -> Path:
    if arg:
        return Path(arg)
    try:
        from google.colab import drive  # noqa: F401
        target = Path("/content/drive/MyDrive")
        if not target.exists():
            for force in (False, True):
                try:
                    drive.mount("/content/drive", force_remount=force)
                    break
                except Exception as exc:
                    say(f"  mount attempt failed ({type(exc).__name__}): {exc}")
        return target / "aai6640"
    except ImportError:
        return Path("./aai6640")


def torch_load(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        return torch.load(path, map_location="cpu", weights_only=False)


# ------------------------------------------------------------------ models
def hf_config(name: str):
    from transformers import AutoConfig, ResNetConfig, ViTConfig
    try:
        return AutoConfig.from_pretrained(name)
    except Exception as exc:
        # offline: the published config.json of each model, reproduced
        say(f"  {name}: hub not reachable ({type(exc).__name__}), using its built-in config")
        if "vit" in name:
            return ViTConfig()                    # identical to vit-base-patch16-224-in21k
        return ResNetConfig(embedding_size=64, hidden_sizes=[64, 128, 256, 512],
                            depths=[2, 2, 2, 2], layer_type="basic", hidden_act="relu",
                            downsample_in_first_stage=False)


class Detector(nn.Module):
    """Backbone, dropout, Linear(dim, 1): the head both stages trained.

    Module names match the checkpoints (backbone.*, head.*), so they load strictly.
    """

    def __init__(self, backbone: nn.Module, dim: int, is_vit: bool):
        super().__init__()
        self.backbone, self.is_vit = backbone, is_vit
        self.drop = nn.Dropout(0.1)
        self.head = nn.Linear(dim, 1)

    def forward(self, pixel_values):
        out = self.backbone(pixel_values=pixel_values)
        feat = out.last_hidden_state[:, 0] if self.is_vit else out.pooler_output.flatten(1)
        return self.head(self.drop(feat)).squeeze(1)


class Deployable(nn.Module):
    """(N, 3, 32, 32) in [0, 1] -> P(AI-generated), preprocessing included."""

    def __init__(self, det: Detector, mean, std):
        super().__init__()
        self.det = det
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, x):
        x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
        return torch.sigmoid(self.det((x - self.mean) / self.std))


def build(key: str) -> Detector:
    from transformers import ResNetModel, ViTModel
    cfg = hf_config(MODELS[key]["name"])
    if key == "vit_base16":
        try:
            cfg._attn_implementation = "eager"   # plain matmul attention exports everywhere
        except Exception:
            pass
        return Detector(ViTModel(cfg, add_pooling_layer=False), cfg.hidden_size, True)
    return Detector(ResNetModel(cfg), cfg.hidden_sizes[-1], False)


def load(key: str, root: Path) -> Detector:
    spec = MODELS[key]
    path = root / "weights" / spec["ckpt"]
    if not path.exists():
        found = sorted((root / "weights").glob(spec["ckpt"].split("_")[0] + "_*.pt"))
        stop(f"{path} not found. Files that look related: {[p.name for p in found] or 'none'}. "
             f"Pass the right one with --{key.replace('_', '-')}-ckpt.")
    blob = torch_load(path)
    sd = blob["state_dict"] if isinstance(blob, dict) and "state_dict" in blob else blob
    det = build(key)
    missing, unexpected = det.load_state_dict(sd, strict=False)
    # the only tolerated mismatch: a ViT pooler Stage 3 may have created and never used
    bad = [k for k in list(missing) + list(unexpected) if not k.startswith("backbone.pooler.")]
    if bad:
        stop(f"{path.name} does not match the {spec['name']} architecture: {bad[:6]}")
    det.eval()
    n = sum(p.numel() for p in det.parameters() if p.requires_grad)
    say(f"  loaded {path.name:<24} {n:>12,} parameters   strict match")
    return det


# ------------------------------------------------------------------ evaluation
@torch.no_grad()
def torch_probs(model: nn.Module, X: torch.Tensor, device, bs=256) -> np.ndarray:
    model.to(device).eval()
    out = []
    for i in range(0, len(X), bs):
        xb = X[i:i + bs].to(device).float().div(255.0)
        out.append(model(xb).float().cpu())
    model.cpu()
    return torch.cat(out).numpy().astype(np.float64)


def ort_session(path: Path):
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def ort_probs(sess, X: np.ndarray, tta=False, bs=64, label="") -> np.ndarray:
    name = sess.get_inputs()[0].name
    out, t0 = [], time.time()
    for i in range(0, len(X), bs):
        xb = np.ascontiguousarray(X[i:i + bs], dtype=np.float32)
        p = sess.run(None, {name: xb})[0].reshape(-1)
        if tta:
            p = 0.5 * (p + sess.run(None, {name: np.ascontiguousarray(xb[..., ::-1])})[0].reshape(-1))
        out.append(p)
        done = min(i + bs, len(X))
        if label and len(X) > bs and (done == len(X) or (i // bs) % 2 == 1):
            say(f"    {label}: {done:>4}/{len(X)} images  {time.time() - t0:5.0f}s")
    return np.concatenate(out).astype(np.float64)


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, np.float64), 1e-6, 1 - 1e-6)    # sigmoid saturates past ~14
    return np.log(p / (1 - p))


def export(module: nn.Module, path: Path):
    """TorchScript exporter first: mature for HF ViT and ResNet. If a future torch
    has removed it, the torch.export-based one (needs onnxscript) takes over."""
    import warnings
    module.eval().cpu()
    x = torch.rand(2, 3, 32, 32)
    kw = dict(input_names=["x"], output_names=["p_ai"], opset_version=17,
              dynamic_axes={"x": {0: "n"}, "p_ai": {0: "n"}}, do_constant_folding=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)      # legacy-exporter notice
        warnings.simplefilter("ignore", torch.jit.TracerWarning)  # HF's constant shape checks
        try:
            torch.onnx.export(module, (x,), str(path), dynamo=False, **kw)
        except TypeError:             # torch < 2.5: no dynamo argument at all
            torch.onnx.export(module, (x,), str(path), **kw)
        except Exception as exc:      # legacy path gone: use the new exporter
            say(f"  legacy exporter unavailable ({type(exc).__name__}); using dynamo=True")
            torch.onnx.export(module, (x,), str(path), dynamo=True, **kw)
    import onnx
    onnx.checker.check_model(str(path))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def upload_simulation(sess, X: np.ndarray, y: np.ndarray, orig: np.ndarray) -> dict:
    """The gallery as uploads: enlarged to 512 px, reduced with LANCZOS, mirrored copy.

    orig: this file's probabilities on the untouched gallery, already computed."""
    def roundtrip(c):
        big = Image.fromarray(np.transpose(c, (1, 2, 0))).resize((512, 512), Image.BICUBIC)
        return np.asarray(big.resize((32, 32), Image.LANCZOS), np.float32).transpose(2, 0, 1)
    up = ort_probs(sess, np.stack([roundtrip(c) for c in X]) / 255.0, tta=True,
                   label="uploads simulated")
    ai = y == 1
    return {"original 32×32, no resizing": {"ai_caught": float((orig[ai] >= .5).mean()),
                                            "real_accused": float((orig[~ai] >= .5).mean())},
            "LANCZOS + mirrored copy": {"ai_caught": float((up[ai] >= .5).mean()),
                                        "real_accused": float((up[~ai] >= .5).mean())}}


# ------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", help="the aai6640 folder (default: MyDrive/aai6640)")
    ap.add_argument("--out", help="output folder (default: <root>/export)")
    ap.add_argument("--resnet18-ckpt", help="override the ResNet-18 checkpoint filename")
    ap.add_argument("--vit-base16-ckpt", help="override the ViT checkpoint filename")
    ap.add_argument("--parity-extra", type=int, default=128,
                    help="test images beyond the gallery for the ONNX checks")
    ap.add_argument("--skip-accuracy-gate", action="store_true",
                    help="report accuracy without enforcing it (for pipeline testing only)")
    ap.add_argument("--quick", action="store_true",
                    help="evaluate on the check images only, not all 20,000 (testing only; "
                         "implies --skip-accuracy-gate)")
    ap.add_argument("--fp32-vit", action="store_true", help="never quantise the ViT")
    args, _ = ap.parse_known_args(argv)          # tolerate Jupyter's own -f argument

    t_all = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False   # the reference pass must be true fp32
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = find_root(args.root)
    out = Path(args.out) if args.out else root / "export"
    out.mkdir(parents=True, exist_ok=True)
    if args.resnet18_ckpt:
        MODELS["resnet18"]["ckpt"] = args.resnet18_ckpt
    if args.vit_base16_ckpt:
        MODELS["vit_base16"]["ckpt"] = args.vit_base16_ckpt

    import onnxruntime as ort
    import transformers
    say("=" * 78)
    say("EXPORTING THE TRANSFER MODELS FOR THE APP")
    say("=" * 78)
    say(f"  workspace {root}\n  output    {out}\n  device    {device}")
    say(f"  torch {torch.__version__} · transformers {transformers.__version__} · "
        f"onnxruntime {ort.__version__}")

    cache = root / "cache" / "base_cache.pt"
    if not cache.exists():
        stop(f"{cache} not found - Stage 1 builds it.")
    blob = torch_load(cache)
    X_test, y_test = blob["test"]["X"], blob["test"]["Y"].numpy().astype(int)
    del blob
    say(f"  test split {tuple(X_test.shape)}  {int(y_test.sum()):,} AI / {len(y_test):,}")
    if device.type == "cpu":
        say("  no GPU: the full-test-set accuracy check will take a while (Runtime > "
            "Change runtime type > GPU makes it about two minutes)")

    gi = np.array(GALLERY_INDEX)
    Xg = X_test[gi].numpy()
    got = hashlib.sha256(np.ascontiguousarray(Xg).tobytes()).hexdigest()[:16]
    if got != GALLERY_SHA256:
        stop(f"the test split's gallery images hash to {got}, not {GALLERY_SHA256}: this is "
             f"not the cache the app's gallery came from")
    say(f"  gallery    256 images, pixels match the app's copy ({got})")
    rng = np.random.default_rng(2026)
    extra = rng.choice(np.setdiff1d(np.arange(len(y_test)), gi), args.parity_extra, replace=False)
    par_idx = np.concatenate([gi, np.sort(extra)])
    X_par = X_test[par_idx].numpy().astype(np.float32) / 255.0
    eval_idx = par_idx if args.quick else np.arange(len(y_test))

    manifest = {
        "schema": 1,
        "created": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "release_url": RELEASE_URL,
        "environment": {"torch": torch.__version__, "transformers": transformers.__version__,
                        "onnxruntime": ort.__version__},
        "input": {"name": "x", "shape": ["n", 3, 32, 32], "dtype": "float32",
                  "range": [0.0, 1.0], "output": "p_ai, shape [n], P(AI-generated)"},
        "gallery_index": GALLERY_INDEX, "gallery_sha256": GALLERY_SHA256,
        "models": {},
    }

    for key, spec in MODELS.items():
        say("\n" + "-" * 78)
        say(f"{spec['name']}  ->  {spec['file']}")
        say("-" * 78)
        t0 = time.time()
        model = Deployable(load(key, root), spec["mean"], spec["std"])

        # 2. PyTorch on the whole test split reproduces what Stage 4 recorded
        p_all = np.full(len(y_test), np.nan)
        p_all[eval_idx] = torch_probs(model, X_test[eval_idx], device)
        acc = {f"{t:g}": float(((p_all[eval_idx] >= t).astype(int) == y_test[eval_idx]).mean())
               for t in (0.5, TAU_STRICT)}
        for t, a in acc.items():
            rec = spec["recorded"][t]
            ok = abs(a - rec) <= ACC_TOL
            say(f"  test accuracy at tau = {t:<6}  {a:.4f}   recorded {rec:.4f}   "
                + ("(subset - not compared)" if args.quick else ("match" if ok else "MISMATCH")))
            if not ok and not (args.skip_accuracy_gate or args.quick):
                stop(f"{spec['name']} does not reproduce its recorded accuracy - the "
                     f"checkpoint or the preprocessing is not the one Stage 4 evaluated")

        # 3. export, then ONNX against PyTorch on the gallery + held-out images
        fp32 = out / (spec["file"].replace(".onnx", "") + "_fp32.onnx")
        export(model, fp32)
        p_ref = p_all[par_idx]
        p_onnx = ort_probs(ort_session(fp32), X_par, label="ONNX fp32")
        dmax = float(np.abs(p_onnx - p_ref).max())
        say(f"  ONNX fp32 vs PyTorch on {len(par_idx)} images   max |dP| {dmax:.2e}   "
            f"{'ok' if dmax < PARITY_TOL else 'FAIL'}")
        if dmax >= PARITY_TOL:
            stop(f"the exported graph does not reproduce {spec['name']}")

        final, precision, int8_report, p_final = fp32, "fp32", None, p_onnx
        # 4. the ViT is 4x smaller as int8 - if it provably keeps its decisions.
        #    Counting flips on a few hundred images is a noisy gate: one unlucky image
        #    decides it. Instead: measure how far int8 moves the logits (99th percentile
        #    over the check images), then count how much of the WHOLE test set sits that
        #    close to a threshold. Only those images could change their decision, and
        #    only about half of them would be pushed the wrong way.
        if key == "vit_base16" and not args.fp32_vit:
            from onnxruntime.quantization import QuantType, quantize_dynamic
            z_test = logit(p_all[eval_idx])
            for per_channel in (False, True):
                q = out / "vit_base16_int8.onnx"
                quantize_dynamic(str(fp32), str(q), weight_type=QuantType.QInt8,
                                 op_types_to_quantize=["MatMul", "Gemm"],
                                 per_channel=per_channel)
                p_q = ort_probs(ort_session(q), X_par,
                                label=f"int8{' per-channel' if per_channel else ''}")
                dz = np.abs(logit(p_q) - logit(p_onnx))
                shift = float(np.quantile(dz, 0.99))   # the worst 1% may move further
                kept = {f"{t:g}": float(((p_q >= t) == (p_onnx >= t)).mean())
                        for t in (0.5, TAU_STRICT)}
                at_risk = {f"{t:g}": float((np.abs(z_test - logit(t)) < shift).mean())
                           for t in (0.5, TAU_STRICT)}
                passed = (max(at_risk.values()) <= 1 - INT8_AGREE
                          and min(kept.values()) >= INT8_SANITY)
                int8_report = {"per_channel": per_channel, "logit_shift_p99": shift,
                               "logit_shift_max": float(dz.max()),
                               "decisions_kept_on_check_images": kept,
                               "test_share_within_shift_of_threshold": at_risk,
                               "mean_abs_dp": float(np.abs(p_q - p_onnx).mean()),
                               "check_images": int(len(par_idx)), "used": passed}
                say(f"  int8{' per-channel' if per_channel else ''}: 99% of logits move less "
                    f"than {shift:.3f}; test images that close to a threshold: "
                    f"{at_risk['0.5']:.2%} at 0.5, {at_risk[f'{TAU_STRICT:g}']:.2%} at "
                    f"{TAU_STRICT}   {'-> using int8' if passed else '-> not good enough'}")
                if passed:
                    final, precision, p_final = q, "int8", p_q
                    break
                q.unlink(missing_ok=True)
            if precision == "fp32":
                say("  keeping fp32 (327 MB): it works, but needs about 1 GB on Streamlit "
                    "Cloud, above the 690 MB it guarantees")

        dest = out / spec["file"]
        if dest.exists():
            dest.unlink()
        final.replace(dest)
        if final != fp32:
            fp32.unlink(missing_ok=True)

        sess = ort_session(dest)
        g_onnx = p_final[:len(gi)]              # the check images begin with the gallery
        size = dest.stat().st_size
        manifest["models"][key] = {
            "file": spec["file"], "sha256": sha256(dest), "bytes": size, "precision": precision,
            "checkpoint": spec["ckpt"], "backbone": spec["name"],
            "preprocess": "bilinear 32->224 (align_corners=False), then (x - mean) / std",
            "mean": spec["mean"], "std": spec["std"],
            "test_accuracy": acc, "test_images": int(len(eval_idx)),
            "recorded_accuracy": spec["recorded"],
            "parity": {"max_abs_dp_fp32_vs_torch": dmax, "images": int(len(par_idx))},
            "int8": int8_report,
            "gallery_torch_probs": [round(float(v), 6) for v in p_all[gi]],
            "gallery_onnx_probs": [round(float(v), 6) for v in g_onnx],
            "upload_simulation": upload_simulation(sess, Xg, y_test[gi], g_onnx),
        }
        say(f"  wrote {dest.name}  {size / 1024**2:.1f} MB  {precision}  "
            f"({time.time() - t0:.0f}s)")
        del model, p_all
        if device.type == "cuda":
            torch.cuda.empty_cache()

    (out / "onnx_manifest.json").write_text(json.dumps(manifest, indent=1))
    say("\n" + "=" * 78)
    say(f"DONE in {(time.time() - t_all) / 60:.1f} min. Three files in {out}:")
    for key, m in manifest["models"].items():
        say(f"  {m['file']:<20} {m['bytes'] / 1024**2:7.1f} MB   {m['precision']}")
    say("  onnx_manifest.json")
    say("\nNext:")
    say("  1. Copy onnx_manifest.json into the repo's models/ folder and commit it.")
    say("  2. On GitHub: Releases > Draft a new release > tag  models-v1  > drag in the")
    say("     two .onnx files > Publish. The app downloads them once and checks each")
    say("     against the SHA-256 in the manifest.")
    say("     (Or commit the .onnx files into models/ directly if each is under 100 MB.)")
    return manifest


if __name__ == "__main__":
    main()
