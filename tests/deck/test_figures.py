import json

from deck import figures


def _stats(tmp_path):
    runs = []
    for lang, n in (("de", 7), ("en", 7), ("pt", 4)):
        for k, arch in enumerate(("scratch_cnn", "resnet_ft", "dilated_cnn", "mlp", "mlp_ovr")):
            rid = f"{arch}_{lang}"
            uar = 0.4 + 0.05 * k
            runs.append(dict(id=rid, arch=arch, language=lang, protocol="holdout", speaker_independent=True,
                             accuracy=uar, uar=uar, macro_f1=uar, params=1000, size_mb=1, latency_ms=1))
            classes = ["anger", "happiness", "sadness", "neutral", "fear", "disgust", "surprise"][:n]
            (tmp_path / f"{rid}.json").write_text(json.dumps(dict(
                id=rid, classes=classes, confusion=[[5 if i == j else 1 for j in range(n)] for i in range(n)])))
    (tmp_path / "index.json").write_text(json.dumps(dict(runs=runs)))
    return tmp_path


def test_best_cnn_ignores_non_cnn_models(tmp_path):
    index = json.loads((_stats(tmp_path) / "index.json").read_text())
    assert figures.best_cnn(index, "en")["arch"] == "dilated_cnn"      # mlp_ovr scores higher but is not a CNN


def test_result_figures_are_written(tmp_path):
    stats = _stats(tmp_path)
    out = tmp_path / "out"
    paths = figures.make_results(stats, out)
    assert set(paths) == {"cnn_results", "confusion", "all_models"}
    assert figures.make_egg(stats, out).exists()                        # placeholder panel when validation was not run
    assert all(p.exists() and p.stat().st_size > 5000 for p in paths.values())


def test_qr(tmp_path):
    assert figures.make_qr("https://example.org", tmp_path).exists()
