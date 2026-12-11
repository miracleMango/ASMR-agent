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


@pytest.fixture(scope="session")
def sofa_path(tmp_path_factory):
    """An asymmetric, fully local HRIR fixture with known tap positions."""
    import numpy as np
    import sofar

    from asmr_agent.render.audio import SAMPLE_RATE

    positions = [[0, 0, 1], [90, 0, 1], [180, 0, 1], [270, 0, 1]]
    hrir = np.zeros((len(positions), 2, 32))
    hrir[0, :, 2] = 0.7
    hrir[1, 0, 1], hrir[1, 1, 14] = 1, 0.25
    hrir[2, :, 4] = 0.5
    hrir[3, 0, 14], hrir[3, 1, 1] = 0.25, 1
    hrir[:, :, -1] = 0.01
    sofa = sofar.Sofa("SimpleFreeFieldHRIR")
    sofa.SourcePosition = positions
    sofa.Data_SamplingRate = SAMPLE_RATE
    sofa.Data_IR = hrir
    path = tmp_path_factory.mktemp("hrtf") / "test_hrir.sofa"
    sofar.write_sofa(str(path), sofa)
    return path


@pytest.fixture
def sweep():
    import numpy as np
    from scipy.signal import chirp

    from asmr_agent.render.audio import SAMPLE_RATE, normalize_asset

    duration = 4
    t = np.arange(SAMPLE_RATE * duration) / SAMPLE_RATE
    return normalize_asset(chirp(t, f0=150, t1=duration, f1=8000, method="logarithmic") * np.hanning(len(t)))


@pytest.fixture
def pink():
    import numpy as np

    from asmr_agent.render.audio import SAMPLE_RATE, normalize_asset

    def make_pink(seconds: float, sample_rate: int = SAMPLE_RATE):
        size = round(seconds * sample_rate)
        fft = np.fft.rfft(np.random.default_rng(14).standard_normal(size))
        fft[0] = 0
        fft[1:] /= np.sqrt(np.fft.rfftfreq(size)[1:])
        return normalize_asset(np.fft.irfft(fft, n=size))

    return make_pink
