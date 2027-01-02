"""The README results block must match the committed JSON in results/summary/."""
import importlib.util
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("summarize_results", os.path.join(ROOT, "scripts", "summarize_results.py"))
summarize = importlib.util.module_from_spec(spec)
spec.loader.exec_module(summarize)


def test_readme_block_matches_results():
    assert summarize.main(["--check"]) == 0


def test_known_values_from_v2_runs():
    runs = summarize.load_runs()
    assert sorted(runs) == [42, 43, 44]
    unsteered = [summarize.condition(runs[s], "unsteered")[0] for s in (42, 43, 44)]
    assert sum(unsteered) / 3 == pytest.approx(0.388, abs=5e-4)
    idx, acc = summarize.condition(runs[42], "random_remove")
    assert acc == pytest.approx(0.85)
    assert 0.32 < idx < 0.39


def test_stale_block_detected(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text(f"intro\n{summarize.START}\nold numbers\n{summarize.END}\nrest\n")
    assert summarize.main(["--check", "--readme", str(readme)]) == 1
    assert summarize.main(["--update-readme", "--readme", str(readme)]) == 0
    assert summarize.main(["--check", "--readme", str(readme)]) == 0
    assert readme.read_text().endswith("rest\n")
