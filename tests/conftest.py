import os
from pathlib import Path

import pytest

from condsteer.spec import load_spec

os.environ.setdefault("HF_HUB_OFFLINE", "1")

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def harm_spec():
    return load_spec(ROOT / "specs" / "harm_refusal.yaml")


@pytest.fixture(scope="session")
def tiny_model():
    from condsteer.steering.model import load_model

    return load_model(
        "hf-internal-testing/tiny-random-LlamaForCausalLM", dtype="float32", device="cpu"
    )
