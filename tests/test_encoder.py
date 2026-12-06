import os
import tempfile
from pathlib import Path

import music21
import numpy as np
import pytest
from helpers import load_pm, write_midi

import midi_tse.encoder as encoder_module
from midi_tse import sources
from midi_tse.channels import column_names
from midi_tse.chords import QUALITIES
from midi_tse.encoder import MidiTimeSeriesEncoder

SRC = Path(__file__).resolve().parents[1] / "src"

# 120 bpm, so one quarter = 480 ticks = 0.5 s.
# Channel 0: C major (0-4 quarters), then A minor (4-8 quarters).
# Channel 1: melody C5 (0-4 quarters), then A4 (4-8 quarters).
CHORDS = [(60, 0, 1920, 0), (64, 0, 1920, 0), (67, 0, 1920, 0),
          (57, 1920, 3840, 0), (60, 1920, 3840, 0), (64, 1920, 3840, 0)]
MELODY = [(72, 0, 1920, 1), (69, 1920, 3840, 1)]


@pytest.fixture
def piece(tmp_path):
    return write_midi(tmp_path / "piece.mid", CHORDS + MELODY)


def test_shape_and_layout_follow_the_voice_count(piece):
    X, meta = MidiTimeSeriesEncoder(str(piece)).encode_array()
    assert X.shape == (32, 3 * 2 + 19)  # 8 quarters / 0.25 = 32 steps
    assert meta["T"] == 32 and meta["F"] == X.shape[1]
    assert meta["columns"] == column_names(2)


def test_chord_channels_follow_the_harmony(piece):
    X, meta = MidiTimeSeriesEncoder(str(piece)).encode_array()
    names = meta["columns"]
    cs, cc = names.index("root_sin"), names.index("root_cos")
    t_c, t_a = 8, 24  # 2 quarters and 6 quarters in grid steps

    assert (X[t_c, cs], X[t_c, cc]) == pytest.approx((0.0, 1.0), abs=1e-6)
    a_angle = 2 * np.pi * 9 / 12
    assert (X[t_a, cs], X[t_a, cc]) == pytest.approx((np.sin(a_angle), np.cos(a_angle)), abs=1e-6)
    assert X[t_c, names.index("qual_maj")] == 1.0
    assert X[t_a, names.index("qual_min")] == 1.0


def test_harmonic_boundaries_mark_the_chord_changes(piece):
    X, meta = MidiTimeSeriesEncoder(str(piece)).encode_array()
    hb = X[:, meta["columns"].index("hb")]
    assert hb[0] == 1.0 and hb[16] == 1.0
    assert hb.sum() == 2.0


def test_voice_channels_hold_pitch_and_duration(piece):
    X, meta = MidiTimeSeriesEncoder(str(piece)).encode_array()
    pitch_cols = [meta["columns"].index(f"v{v}_pitch") for v in range(2)]
    dur_cols = [meta["columns"].index(f"v{v}_dur") for v in range(2)]
    assert any(np.isclose(X[0, c], 72 / 127) for c in pitch_cols)
    assert any(X[0, c] == 1.0 for c in dur_cols)  # four-quarter note, capped


def test_chordify_runs_once_per_encode(piece, monkeypatch):
    calls = []
    real = encoder_module.chord_events

    def counting(score):
        calls.append(1)
        return real(score)

    monkeypatch.setattr(encoder_module, "chord_events", counting)
    MidiTimeSeriesEncoder(str(piece)).encode_array()
    assert len(calls) == 1


def test_unrecognised_sonorities_are_counted_not_hidden(tmp_path):
    cluster = write_midi(tmp_path / "cluster.mid", [(60, 0, 480), (61, 0, 480), (66, 0, 480)])
    _, meta = MidiTimeSeriesEncoder(str(cluster)).encode_array()
    assert meta["other_steps"] > 0


def test_notes_shorter_than_one_grid_step_are_kept(tmp_path):
    short = write_midi(tmp_path / "short.mid", [(60, 0, 24)])  # 0.05 quarter, grid step 0.25
    X, meta = MidiTimeSeriesEncoder(str(short)).encode_array()
    pitch_cols = [meta["columns"].index(f"v{v}_pitch") for v in range(meta["voices"])]
    assert any(np.isclose(X[0, c], 60 / 127) for c in pitch_cols)


def test_max_seconds_truncates_the_piece(tmp_path):
    path = write_midi(tmp_path / "trunc.mid", [(60, 0, 480), (62, 1920, 2400)])
    X, meta = MidiTimeSeriesEncoder(str(path), max_seconds=1.0).encode_array()
    assert X.shape[0] == 8  # 1 s = 2 quarters = 8 steps
    pitch_cols = [meta["columns"].index(f"v{v}_pitch") for v in range(meta["voices"])]
    assert not any(np.isclose(X[:, c], 62 / 127).any() for c in pitch_cols)


def test_path_and_pretty_midi_inputs_encode_the_same(piece):
    from_path, _ = MidiTimeSeriesEncoder(str(piece)).encode_array()
    from_pm, _ = MidiTimeSeriesEncoder(load_pm(piece)).encode_array()
    assert np.allclose(from_path, from_pm)


def test_music21_score_input_is_accepted(piece):
    score = music21.converter.parse(str(piece))
    X, _ = MidiTimeSeriesEncoder(score).encode_array()
    assert X.shape[0] == 32


def test_temporary_midi_files_are_removed(piece, tmp_path, monkeypatch):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    sources.load_source(load_pm(piece))
    assert os.listdir(scratch) == []


def test_encode_returns_a_torch_tensor(piece):
    torch = pytest.importorskip("torch")
    tensor, meta = MidiTimeSeriesEncoder(str(piece)).encode()
    assert isinstance(tensor, torch.Tensor)
    assert tuple(tensor.shape) == (meta["T"], meta["F"])


def test_no_personal_paths_remain_in_the_package():
    for py in SRC.rglob("*.py"):
        text = py.read_text(encoding="utf-8")
        assert "Users/" not in text and "C:/" not in text, py.name


def test_plot_channels_draws_without_a_display(piece):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    pytest.importorskip("torch")
    enc = MidiTimeSeriesEncoder(str(piece))
    with pytest.raises(RuntimeError):
        enc.plot_channels()
    enc.encode()
    enc.plot_channels(max_steps=32, voice_for_rest=0)
    with pytest.raises(ValueError):
        enc.plot_channels(voice_for_rest=5)
