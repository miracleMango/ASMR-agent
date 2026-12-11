import numpy as np
import pytest
from scipy.ndimage import uniform_filter1d

from asmr_agent.config import load_config
from asmr_agent.render.audio import SAMPLE_RATE
from asmr_agent.render.spatial import BLOCK_SAMPLES, HRTF, block_positions, render_motion, render_static, sofa_azimuth
from asmr_agent.score.schema import Spatial


@pytest.mark.parametrize(("score_az", "sofa_az", "near"), [(-90, 90, 0), (90, 270, 1)])
def test_sofa_conversion_and_side_energy(sofa_path, score_az, sofa_az, near):
    assert sofa_azimuth(score_az) == sofa_az
    hrtf = HRTF(sofa_path)
    pulse = np.array([1.0], dtype=np.float32)
    binaural = render_static(pulse, hrtf, SAMPLE_RATE, score_az, 0, 0.5)
    energy = np.sum(binaural**2, axis=0)
    assert energy[near] > 4 * energy[1 - near]
    assert len(binaural) == hrtf.impulses.shape[1]


def test_motion_uses_short_path_and_inherited_duplicate_frames():
    spatial = Spatial(azimuth_deg=170, distance_m=2, motion=[
        {"t": 2, "az": -170, "el": 10}, {"t": 2, "dist": 1},
    ])
    blocks = block_positions(spatial, 16, BLOCK_SAMPLES)
    assert blocks.shape == (1, 3)
    np.testing.assert_allclose(
        block_positions(spatial, 4 * BLOCK_SAMPLES, BLOCK_SAMPLES),
        [[170, 0, 2], [-180, 5, 1.5], [-170, 10, 1], [-170, 10, 1]],
    )


def test_motion_no_clicks(sofa_path, sweep):
    hrtf = HRTF(sofa_path)
    spatial = Spatial(azimuth_deg=-90, distance_m=1.6, motion=[
        {"t": 2, "az": 0}, {"t": 4, "az": 90, "dist": 0.12},
    ])
    rendered = render_motion(sweep, hrtf, SAMPLE_RATE, block_positions(spatial, len(sweep), SAMPLE_RATE))
    assert len(rendered) == len(sweep) + hrtf.impulses.shape[1] - 1
    assert np.sum(rendered[:SAMPLE_RATE, 0]**2) > 4 * np.sum(rendered[:SAMPLE_RATE, 1]**2)
    assert np.sum(rendered[-SAMPLE_RATE:, 1]**2) > 4 * np.sum(rendered[-SAMPLE_RATE:, 0]**2)

    config = load_config()
    window = round(config["features"]["frame_s"] * SAMPLE_RATE)
    local_rms = np.sqrt(np.maximum(0, uniform_filter1d(rendered.astype(np.float64)**2, window, axis=0)))
    jumps = np.abs(np.diff(rendered, axis=0))
    # The windowed chirp has no abrupt intentional onsets to exclude.
    assert np.count_nonzero(jumps > config["qa"]["click_local_rms_multiplier"] * local_rms[1:]) == 0


def test_overlap_add_keeps_tail_and_matches_static_position(sofa_path, sweep):
    hrtf = HRTF(sofa_path)
    spatial = Spatial(azimuth_deg=30, elevation_deg=0, distance_m=0.12)
    sweep = sweep[:BLOCK_SAMPLES + 19].copy()
    sweep[-1] = 0.25
    motion = render_motion(sweep, hrtf, SAMPLE_RATE, block_positions(spatial, len(sweep), SAMPLE_RATE))
    static = render_static(sweep, hrtf, SAMPLE_RATE, 30, 0, 0.12)
    np.testing.assert_allclose(motion, static, atol=1e-7, rtol=1e-6)
    assert np.all(np.abs(motion[-1]) > 0)
