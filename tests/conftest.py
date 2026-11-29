from pathlib import Path

import pytest

from condsteer.spec import load_spec

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def harm_spec():
    return load_spec(ROOT / "specs" / "harm_refusal.yaml")
