"""Chord labels: the root pitch class and a quality name for each harmonic event."""
import music21

# Interval sets measured from the root. Keys are stored sorted, because the
# lookup sorts the intervals before matching.
QUALITY_PATTERNS = {
    (0, 4, 7): "maj",
    (0, 3, 7): "min",
    (0, 3, 6): "dim",
    (0, 4, 8): "aug",
    (0, 4, 7, 11): "maj7",
    (0, 4, 7, 10): "7",
    (0, 3, 7, 10): "min7",
    (0, 3, 6, 10): "dim7",
    (0, 2, 4, 7, 10): "9",
    (0, 2, 4, 7, 11): "maj9",
    (0, 2, 3, 7, 10): "min9",
}

# Fixed global vocabulary, so that a quality code means the same thing in every
# piece. Anything outside the patterns is "other" and is counted, not hidden.
QUALITIES = tuple(QUALITY_PATTERNS.values()) + ("other",)


def classify_quality(pitch_classes, root_pc):
    """Quality name for a set of pitch classes read from a given root."""
    intervals = tuple(sorted({(pc - root_pc) % 12 for pc in pitch_classes}))
    return QUALITY_PATTERNS.get(intervals, "other")


def chord_events(score):
    """Harmonic events of a score as (offset_quarters, root_pc, quality) tuples.

    The root comes from music21's Chord.root(), not from a chord-symbol string,
    so no step parses a name such as 'Am'. A new event is recorded only when
    the label changes.
    """
    # Stream.flat is not available in music21 10.x; flatten() is the replacement.
    chordified = score.chordify().flatten()
    events = []
    last = None
    for chord in chordified.getElementsByClass("Chord"):
        pcs = {p.pitchClass for p in chord.pitches}
        if not pcs:
            continue
        root = chord.root()
        root_pc = root.pitchClass if root is not None else None
        quality = "other" if root_pc is None else classify_quality(pcs, root_pc)
        label = (root_pc, quality)
        if label != last:
            events.append((float(chord.offset), root_pc, quality))
            last = label
    return events
