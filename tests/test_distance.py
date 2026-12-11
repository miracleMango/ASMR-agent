import numpy as np
import pytest

from asmr_agent.render.audio import SAMPLE_RATE
from asmr_agent.render.distance import DistanceFilter, air_cutoff_hz, distance_gain_db, ear_gains, nearfield_ild_db, nearfield_shelf_db


@pytest.mark.parametrize(("meters", "gain"), [(0.05, 6), (0.25, 6), (0.5, 0), (1, -20 * np.log10(2)), (10, -20)])
def test_distance_gain(meters, gain):
    assert distance_gain_db(meters) == pytest.approx(gain)


@pytest.mark.parametrize(("meters", "shelf", "air"), [
    (0.05, 6, 20000 / 1.01), (0.175, 3, 20000 / 1.035),
    (0.3, 0, 20000 / 1.06), (10, 0, 20000 / 3),
])
def test_shelf_air_and_ild_formulas(meters, shelf, air):
    assert nearfield_shelf_db(meters) == pytest.approx(shelf)
    assert air_cutoff_hz(meters) == pytest.approx(air)
    assert nearfield_ild_db(meters, -30) == pytest.approx(shelf / 2)
    expected = 10 ** (-shelf / 20)
    assert ear_gains(meters, -90) == pytest.approx([1, expected])
    assert ear_gains(meters, 90) == pytest.approx([expected, 1])


def test_air_filter_at_cutoff_and_shelf_in_deep_bass():
    time = np.arange(SAMPLE_RATE) / SAMPLE_RATE
    cutoff = air_cutoff_hz(10)
    tone = np.sin(2 * np.pi * cutoff * time)
    air = DistanceFilter(SAMPLE_RATE, nearfield=False).process(tone, 10)
    tail = slice(len(tone) // 2, None)
    assert np.linalg.norm(air[tail]) / np.linalg.norm(tone[tail]) == pytest.approx(0.1 / np.sqrt(2), rel=1e-4)

    bass = np.sin(2 * np.pi * 20 * time)
    near = DistanceFilter(SAMPLE_RATE).process(bass, 0.05)
    no_shelf = DistanceFilter(SAMPLE_RATE, nearfield=False).process(bass, 0.05)
    gain = 20 * np.log10(np.linalg.norm(near[tail]) / np.linalg.norm(no_shelf[tail]))
    assert gain == pytest.approx(nearfield_shelf_db(0.05), abs=0.01)
