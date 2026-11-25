import importlib.util
from pathlib import Path


def test_example_runs(capsys):
    path = Path(__file__).resolve().parents[1] / "examples" / "synthetic.py"
    spec = importlib.util.spec_from_file_location("synthetic", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    losses = mod.main(n_parts=60)
    assert losses["smoothed"] < losses["online"] < losses["uncorrected"]
    assert "online" in capsys.readouterr().out
