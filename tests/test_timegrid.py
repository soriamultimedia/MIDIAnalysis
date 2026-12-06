import numpy as np
import pytest
from helpers import load_pm, write_midi

from midi_tse.timegrid import grid_length, label_index, quarter_position


def test_quarter_position_follows_the_tempo_map(tmp_path):
    # 120 bpm for two seconds (four quarters), then 60 bpm.
    path = write_midi(tmp_path / "t.mid", notes=[], tempo_map=[(0, 120.0), (1920, 60.0)])
    pm = load_pm(path)
    # A time-averaged tempo would give 3 s * 90/60 = 4.5 quarters instead.
    assert quarter_position(pm, 3.0) == pytest.approx(5.0)


def test_quarter_position_at_constant_tempo(tmp_path):
    path = write_midi(tmp_path / "c.mid", notes=[], tempo_map=[(0, 120.0)])
    assert quarter_position(load_pm(path), 1.5) == pytest.approx(3.0)


def test_grid_length_covers_the_whole_piece():
    assert grid_length(10.2, 0.25) == 41
    assert grid_length(0.0, 0.25) == 1


def test_label_index_holds_the_last_event_and_does_not_backfill():
    event_q = np.array([1.0, 2.0])
    grid_q = np.arange(0.0, 3.0, 0.5)  # 0, .5, 1, 1.5, 2, 2.5
    idx = label_index(event_q, grid_q)
    assert np.array_equal(idx, [-1, -1, 0, 0, 1, 1])
