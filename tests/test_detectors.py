"""The three-model detector: preprocessing, the registry, and - once the transfer
models are deployed - that the files the app runs reproduce the trained networks.

The ONNX path is exercised with tests/fixtures/mean_pixel.onnx, a 143-byte graph
whose "probability" is the mean pixel, so every number it returns is checkable.
"""
import hashlib
import io
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

from lib import detectors as M
from lib import preprocess as P

ROOT = Path(__file__).resolve().parent.parent
FIXTURE = ROOT / "tests" / "fixtures" / "mean_pixel.onnx"
G = np.load(ROOT / "data" / "gallery.npz", allow_pickle=True)


def png(img, fmt="PNG", **kw) -> bytes:
    b = io.BytesIO()
    img.save(b, fmt, **kw)
    return b.getvalue()


# ------------------------------------------------------------------ preprocessing
def test_32px_upload_reproduces_the_gallery():
    """An upload already at 32x32 must reach the model untouched."""
    for i in range(0, 256, 17):
        chw = G["clean__none"][i]
        _, _, x = P.prepare(png(Image.fromarray(np.transpose(chw, (1, 2, 0)))))
        assert np.array_equal(x[0], chw.astype(np.float32) / 255.0)


def test_transparency_is_composited_on_white():
    _, _, x = P.prepare(png(Image.new("RGBA", (300, 200), (255, 0, 0, 0))))
    assert x.min() == pytest.approx(1.0)


def test_wide_images_are_cropped_not_squashed():
    wide = Image.new("RGB", (600, 200), (0, 0, 0))
    wide.paste((255, 255, 255), (200, 0, 400, 200))           # white centre third
    assert P.prepare(png(wide), crop=True)[2].mean() == pytest.approx(1.0)
    assert P.prepare(png(wide), crop=False)[2].mean() == pytest.approx(1 / 3, abs=0.02)


def test_exif_orientation_is_applied():
    img = Image.new("RGB", (60, 30), (0, 0, 0))
    img.paste((255, 255, 255), (0, 0, 60, 15))                # white top half
    exif = Image.Exif()
    exif[0x0112] = 6                                          # stored rotated 90 degrees
    shown = P.load(png(img, "JPEG", exif=exif.tobytes(), quality=95))
    assert shown.size == (30, 60)


def test_unreadable_upload_raises_cleanly():
    with pytest.raises(P.UploadError):
        P.prepare(b"definitely not an image")


def test_upload_simulation_matches_the_diagnosis():
    """The numbers the page quotes, and lib/preprocess.py's docstring, measured."""
    r = M.upload_simulation()["runs"]
    assert round(r["original 32×32, no resizing"]["ai_caught"], 3) == 0.961
    assert round(r["old app: BILINEAR"]["ai_caught"], 3) == 0.461
    assert round(r["LANCZOS"]["ai_caught"], 3) == 0.750
    assert round(r["LANCZOS + mirrored copy"]["ai_caught"], 3) == 0.773
    assert all(v["real_accused"] == 0.0 for k, v in r.items() if k != "original 32×32, no resizing")


# ------------------------------------------------------------------ registry
def test_cnn_is_always_live_and_matches_the_numpy_model():
    from lib.model import predict
    x = G["clean__none"][:8].astype(np.float32) / 255.0
    assert np.allclose(M.predict("cnn", x), predict(x))
    assert M.SPECS[0] in M.live()


def test_tta_averages_with_the_mirror():
    x = G["clean__none"][:4].astype(np.float32) / 255.0
    want = 0.5 * (M.predict("cnn", x) + M.predict("cnn", x[..., ::-1].copy()))
    assert np.allclose(M.predict("cnn", x, tta=True), want)


def test_wrong_input_shape_is_refused():
    with pytest.raises(ValueError):
        M.predict("cnn", np.zeros((1, 32, 32, 3), np.float32))


def test_specs_match_stage4():
    s4 = {r["name"].split(" (")[0]: r for r in
          json.loads((ROOT / "data" / "stage4_results.json").read_text())["models"]}
    for s in M.SPECS:
        assert s4[s.name]["params"] == s.params
        assert round(s4[s.name]["test_acc"], 4) == s.clean_acc


@pytest.fixture
def deployed(tmp_path, monkeypatch):
    """A models/ folder and manifest of our own, and a clean registry around each test."""
    models = tmp_path / "models"
    models.mkdir()
    monkeypatch.setattr(M, "MODEL_DIR", models)
    monkeypatch.setattr(M, "MANIFEST", models / "onnx_manifest.json")
    monkeypatch.setattr(M, "CACHE_DIR", tmp_path / "cache")
    M._registry.clear()
    yield models
    M._registry.clear()


def write_manifest(models: Path, sha: str, release: Path | None = None):
    man = {"models": {"resnet18": {"file": "resnet18.onnx", "sha256": sha}}}
    if release is not None:
        man["release_url"] = release.as_uri()
    (models / "onnx_manifest.json").write_text(json.dumps(man))


SHA = hashlib.sha256(FIXTURE.read_bytes()).hexdigest()


def test_not_deployed_without_files_or_manifest(deployed):
    assert M.session("resnet18") == (None, "not deployed")
    assert [s.key for s in M.live()] == ["cnn"]


def test_local_file_with_matching_manifest_runs(deployed):
    shutil.copy(FIXTURE, deployed / "resnet18.onnx")
    write_manifest(deployed, SHA)
    x = np.random.default_rng(0).random((5, 3, 32, 32), dtype=np.float32)
    assert M.session("resnet18")[1] == "live"
    assert np.allclose(M.predict("resnet18", x), x.mean(axis=(1, 2, 3)), atol=1e-6)


def test_local_file_without_manifest_runs_unverified(deployed):
    shutil.copy(FIXTURE, deployed / "resnet18.onnx")
    assert M.session("resnet18")[1] == "live, unverified"


def test_a_file_that_does_not_match_its_manifest_is_refused(deployed):
    shutil.copy(FIXTURE, deployed / "resnet18.onnx")
    write_manifest(deployed, "0" * 64)
    sess, why = M.session("resnet18")
    assert sess is None and "does not match" in why


def test_release_download_is_verified_and_cached(deployed, tmp_path):
    release = tmp_path / "release"
    release.mkdir()
    shutil.copy(FIXTURE, release / "resnet18.onnx")
    write_manifest(deployed, SHA, release)                    # file:// stands in for GitHub
    assert M.session("resnet18")[1] == "live"
    assert (M.CACHE_DIR / "resnet18.onnx").exists()


def test_a_tampered_download_is_discarded(deployed, tmp_path):
    release = tmp_path / "release"
    release.mkdir()
    (release / "resnet18.onnx").write_bytes(b"not the model")
    write_manifest(deployed, SHA, release)
    sess, why = M.session("resnet18")
    assert sess is None and why.startswith("download failed")
    assert not (M.CACHE_DIR / "resnet18.onnx").exists()


def test_page_with_all_three_models_deployed(deployed):
    """Deployed transfer models join the gallery live, replacing the recorded ViT."""
    for key in ("resnet18", "vit_base16"):
        shutil.copy(FIXTURE, deployed / f"{key}.onnx")
    at = AppTest.from_file(str(ROOT / "views" / "live_detector.py"), default_timeout=240).run()
    assert not at.exception, [e.message for e in at.exception]
    cols = list(at.dataframe[0].value.columns)
    assert [c for c in cols if c.endswith("P(AI)")] == [
        "BaselineCNN P(AI)", "ResNet-18 P(AI)", "ViT-Base/16 P(AI)"]
    assert not [t for t in at.toggle if t.key == "g_vit"]     # nothing recorded to compare


# ------------------------------------------------------------------ recorded ViT
Z3 = np.load(ROOT / "data" / "stage3_predictions.npz", allow_pickle=True)
Z3_KEYS = [str(k) for k in Z3["keys"]]
SUBSET = np.load(ROOT / "data" / "stage3_subset_index.npy")


def test_stage3_subset_is_recovered_exactly():
    """torch.randperm(20000, seed 2026)[:5000], regenerated: proven without torch."""
    full = np.load(ROOT / "data" / "stage3_clean.npz", allow_pickle=True)
    assert len(SUBSET) == 5000 and len(np.unique(SUBSET)) == 5000
    assert (full["labels"][SUBSET] == Z3["labels"]).all()                 # all 5,000
    for arm in ("nearest", "bilinear", "lanczos"):
        clean = Z3["probs"][Z3_KEYS.index(f"vit-{arm}|clean|none")]
        assert np.abs(full[arm][SUBSET] - clean).max() < 1e-4


def test_recorded_vit_values_come_from_stage3():
    from lib import data as D
    rec = D.vit_recorded()
    assert len(rec) == 68
    row = {int(t): r for r, t in enumerate(SUBSET)}
    for pos, by_cond in rec.items():
        assert G["labels"][pos] == Z3["labels"][row[int(G["index"][pos])]]
        assert len(by_cond) == 14
        for cond, p in by_cond.items():
            k = "vit-bilinear|" + cond.replace(" ", "|", 1)
            assert p == pytest.approx(float(Z3["probs"][Z3_KEYS.index(k)][row[int(G["index"][pos])]]))


def test_gallery_compares_cnn_with_the_recorded_vit():
    at = AppTest.from_file(str(ROOT / "views" / "live_detector.py"), default_timeout=240).run()
    assert not at.exception
    assert at.toggle(key="g_vit").value is True
    cols = list(at.dataframe[0].value.columns)
    assert "BaselineCNN P(AI)" in cols and "ViT-Base/16 P(AI)" in cols
    at.toggle(key="g_vit").set_value(False).run()                       # all 256 images
    assert not at.exception


@pytest.mark.parametrize("rule", ["Balanced · τ = 0.50", f"Strict · τ = {M.TAU_STRICT:.3f}"])
def test_gallery_rules(rule):
    at = AppTest.from_file(str(ROOT / "views" / "live_detector.py"), default_timeout=240).run()
    at.radio(key="g_rule").set_value(rule).run()
    assert not at.exception


# ------------------------------------------------------------------ deployed weights
MANIFEST = json.loads((ROOT / "models" / "onnx_manifest.json").read_text()) \
    if (ROOT / "models" / "onnx_manifest.json").exists() else None
needs_manifest = pytest.mark.skipif(MANIFEST is None, reason="transfer models not exported yet")


@needs_manifest
def test_manifest_describes_this_gallery():
    assert MANIFEST["gallery_index"] == [int(i) for i in G["index"]]
    pix = hashlib.sha256(np.ascontiguousarray(G["clean__none"]).tobytes()).hexdigest()[:16]
    assert MANIFEST["gallery_sha256"] == pix


@needs_manifest
def test_exported_vit_reproduces_the_stage3_run():
    """The checkpoint, rebuilt and re-preprocessed, gives Stage 3's own answers."""
    s3 = np.load(ROOT / "data" / "stage3_clean.npz", allow_pickle=True)["bilinear"]
    ref = s3[np.array(MANIFEST["gallery_index"])]
    got = np.array(MANIFEST["models"]["vit_base16"]["gallery_torch_probs"])
    assert np.abs(got - ref).max() < 0.01                     # fp32 now, fp16 autocast then
    assert ((got >= 0.5) == (ref >= 0.5)).mean() >= 0.99


@needs_manifest
@pytest.mark.parametrize("key", ["resnet18", "vit_base16"])
def test_exported_accuracy_matches_stage4(key):
    m = MANIFEST["models"][key]
    for t, rec in m["recorded_accuracy"].items():
        assert abs(m["test_accuracy"][t] - rec) <= 0.002


@needs_manifest
@pytest.mark.parametrize("key", ["resnet18", "vit_base16"])
def test_deployed_file_reproduces_the_trained_model(key):
    """Runs only where the .onnx file is reachable - locally or from the release."""
    M._registry.clear()
    sess, why = M.session(key)
    if sess is None:
        pytest.skip(f"{key}: {why}")
    m = MANIFEST["models"][key]
    p = M.predict(key, G["clean__none"].astype(np.float32) / 255.0)
    assert np.abs(p - np.array(m["gallery_onnx_probs"])).max() < 1e-4
    torch_p = np.array(m["gallery_torch_probs"])
    if m["precision"] == "fp32":
        assert np.abs(p - torch_p).max() < 2e-4
    else:
        for t in (0.5, M.TAU_STRICT):
            assert ((p >= t) == (torch_p >= t)).mean() >= 0.98
