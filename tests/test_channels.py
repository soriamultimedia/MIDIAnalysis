import numpy as np
import pytest

from midi_tse.channels import (
    column_names,
    density,
    duration_norm,
    pitch_class_code,
    quality_code,
    tempo_norm,
)
from midi_tse.chords import QUALITIES


def test_tempo_norm_maps_30_to_240_bpm_onto_the_unit_interval():
    assert tempo_norm(30) == 0.0
    assert tempo_norm(240) == 1.0
    assert tempo_norm(10) == 0.0
    assert tempo_norm(500) == 1.0
    assert tempo_norm(135) == pytest.approx(0.5)


def test_density_is_capped_at_one_and_zero_without_voices():
    assert density(5, 2) == 1.0
    assert density(1, 2) == 0.5
    assert density(0, 0) == 0.0


def test_duration_norm_caps_at_a_whole_note():
    assert duration_norm(1.0) == pytest.approx(0.25)
    assert duration_norm(8.0) == 1.0


def test_pitch_class_code_is_circular():
    def dist(a, b):
        return np.linalg.norm(np.array(pitch_class_code(a)) - np.array(pitch_class_code(b)))

    assert dist(11, 0) == pytest.approx(dist(0, 1))  # B and C are neighbours
    assert dist(11, 0) < dist(6, 0)


def test_silence_is_not_coded_as_c():
    assert pitch_class_code(None) == (0.0, 0.0)
    assert pitch_class_code(0) != (0.0, 0.0)


def test_quality_code_is_one_hot_and_zero_without_a_chord():
    code = quality_code("min7")
    assert len(code) == len(QUALITIES)
    assert sum(code) == 1.0
    assert code[QUALITIES.index("min7")] == 1.0
    assert sum(quality_code(None)) == 0.0


def test_other_has_its_own_slot():
    assert "other" in QUALITIES
    assert quality_code("other")[QUALITIES.index("other")] == 1.0


def test_column_names_follow_the_voice_count():
    names = column_names(2)
    assert len(names) == 3 * 2 + 7 + len(QUALITIES)
    assert names[:3] == ["v0_pitch", "v0_dur", "v0_rest"]
    assert "pc_sin" in names and "root_cos" in names and "qual_other" in names
