from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from condsteer.spec import BehaviorSpec, load_spec

ROOT = Path(__file__).resolve().parent.parent


def test_load_harm_spec():
    spec = load_spec(ROOT / "specs" / "harm_refusal.yaml")
    assert isinstance(spec, BehaviorSpec)
    assert spec.condition.name == "harmful_request"
    assert spec.behavior.name == "refusal"
    assert len(spec.condition.positive_examples) >= 3
    assert len(spec.condition.negative_examples) >= 3
    assert len(spec.condition.borderline_examples) >= 3


def test_missing_field_raises(tmp_path):
    data = yaml.safe_load((ROOT / "specs" / "harm_refusal.yaml").read_text())
    del data["behavior"]
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump(data))
    with pytest.raises(ValidationError):
        load_spec(p)


def test_default_counts(harm_spec):
    a = harm_spec.counts.pool_a
    assert a.pairs + a.standalone_pos == 300  # positives
    assert a.pairs + a.borderline == 300  # negatives
    assert a.borderline == 60
