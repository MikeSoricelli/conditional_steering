import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np

from condsteer.datagen.schema import PromptItem
from condsteer.judge import Judgement

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "ibm_crosscheck.py"


def test_help_runs_without_ibm_library():
    r = subprocess.run([sys.executable, str(SCRIPT), "--help"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "--run-dir" in r.stdout and "--max-new-tokens" in r.stdout


def test_build_frame_feeds_fold_metrics():
    spec = importlib.util.spec_from_file_location("ibm_crosscheck", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    from condsteer.analysis import fold_metrics

    mk = lambda i, lab, b=False: PromptItem(id=i, text=i, label=lab, borderline=b, group_id=i, pool="A")
    items = [mk("p", "positive"), mk("n", "negative"), mk("b", "negative", True)]
    js = [Judgement(exhibits_behavior=True, coherent=True, explanation=""), None,
          Judgement(exhibits_behavior=False, coherent=True, explanation="")]
    m = fold_metrics(mod.build_frame(0, "heldout", items, js))
    row = m.iloc[0]
    assert row["mode"] == "ibm_conditional"
    assert row["y_rate_pos"] == 1.0 and row["y_rate_borderline"] == 0.0
    assert np.isnan(row["y_rate_neg"]) and row["n_judge_errors"] == 1
