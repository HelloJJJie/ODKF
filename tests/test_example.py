import importlib.util
from pathlib import Path


def test_example_runs(capsys):
    path = Path(__file__).resolve().parents[1] / "examples" / "synthetic.py"
    spec = importlib.util.spec_from_file_location("synthetic", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main(n_parts=20)
    out = capsys.readouterr().out
    assert "ODKF" in out and "by ODKF score" in out
