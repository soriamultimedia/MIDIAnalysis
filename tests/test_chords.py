import music21
import pytest

from midi_tse.chords import QUALITY_PATTERNS, chord_events, classify_quality


def _score_with_chords(chords):
    """chords: list of (offset_quarters, [midi pitches], duration_quarters)."""
    part = music21.stream.Part()
    for offset, pitches, dur in chords:
        c = music21.chord.Chord(pitches)
        c.quarterLength = dur
        part.insert(offset, c)
    score = music21.stream.Score()
    score.insert(0, part)
    return score


def test_pattern_keys_are_stored_sorted():
    # The lookup sorts the interval tuple, so an unsorted key can never match.
    for key in QUALITY_PATTERNS:
        assert key == tuple(sorted(key))


def test_every_pattern_is_recognised_from_any_root():
    for intervals, name in QUALITY_PATTERNS.items():
        root = 5
        pcs = {(root + i) % 12 for i in intervals}
        assert classify_quality(pcs, root) == name


def test_minor_triad_is_minor_not_major():
    assert classify_quality({9, 0, 4}, 9) == "min"


def test_unrecognised_set_is_other_and_not_major():
    assert classify_quality({0, 1, 6}, 0) == "other"


def test_dominant_seventh_is_labelled_7():
    assert classify_quality({7, 11, 2, 5}, 7) == "7"


def test_chord_events_take_the_root_from_music21_for_a_minor_chord():
    score = _score_with_chords([(0.0, [57, 60, 64], 1.0)])  # A3 C4 E4
    events = chord_events(score)
    assert events == [(0.0, 9, "min")]


def test_chord_events_take_the_root_for_a_dominant_seventh():
    score = _score_with_chords([(0.0, [55, 59, 62, 65], 1.0)])  # G3 B3 D4 F4
    assert chord_events(score) == [(0.0, 7, "7")]


def test_chord_events_emit_only_when_the_label_changes():
    score = _score_with_chords([
        (0.0, [60, 64, 67], 1.0),
        (1.0, [60, 64, 67], 1.0),
        (2.0, [57, 60, 64], 1.0),
    ])
    events = chord_events(score)
    assert [(q, r, qual) for q, r, qual in events] == [(0.0, 0, "maj"), (2.0, 9, "min")]


def test_chord_offsets_are_in_quarter_notes():
    score = _score_with_chords([(2.5, [60, 64, 67], 1.0)])
    assert chord_events(score)[0][0] == pytest.approx(2.5)


@pytest.mark.parametrize("name", list(QUALITY_PATTERNS.values()))
def test_every_quality_is_recovered_from_a_real_chord_object(name):
    intervals = next(k for k, v in QUALITY_PATTERNS.items() if v == name)
    score = _score_with_chords([(0.0, [60 + i for i in intervals], 1.0)])
    events = chord_events(score)
    assert events[0][2] == name
    assert events[0][1] == 0
