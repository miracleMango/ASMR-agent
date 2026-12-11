from pathlib import Path
import json

import pytest

from asmr_agent.score import validate_score


@pytest.fixture
def example_path():
    return Path(__file__).parent / "fixtures" / "score_example.json"


@pytest.fixture
def score_data(example_path):
    return json.loads(example_path.read_text(encoding="utf-8"))


@pytest.fixture
def voices():
    return {"female_soft_01": {"description": "offline fixture voice"}}


@pytest.fixture
def example_score(score_data, voices):
    return validate_score(score_data, voice_registry=voices)
