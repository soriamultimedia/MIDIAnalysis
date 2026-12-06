"""Column layout and value encodings of the feature matrix."""
import math

from .chords import QUALITIES

# A duration is scaled by a whole note, so that it stays inside [0, 1].
MAX_DURATION_Q = 4.0

GLOBAL_CHANNELS = ("pc_sin", "pc_cos", "tempo", "dens", "hb", "root_sin", "root_cos")


def column_names(num_voices):
    """Names of the columns, in order: per-voice channels, then global ones."""
    names = []
    for v in range(num_voices):
        names += [f"v{v}_pitch", f"v{v}_dur", f"v{v}_rest"]
    names += list(GLOBAL_CHANNELS)
    names += [f"qual_{q}" for q in QUALITIES]
    return names


def tempo_norm(bpm):
    """Tempo clipped to 30-240 bpm and mapped onto [0, 1]."""
    return float((min(max(bpm, 30.0), 240.0) - 30.0) / 210.0)


def density(num_onsets, num_voices):
    """Onsets at a step divided by the voice count, capped at 1."""
    if num_voices <= 0:
        return 0.0
    return float(min(num_onsets / num_voices, 1.0))


def duration_norm(dur_q):
    """Note duration in quarters, scaled by MAX_DURATION_Q and capped at 1."""
    return float(min(dur_q / MAX_DURATION_Q, 1.0))


def pitch_class_code(pc):
    """Circular code (sin, cos) of a pitch class. No pitch class gives (0, 0)."""
    if pc is None:
        return (0.0, 0.0)
    angle = 2.0 * math.pi * pc / 12.0
    return (math.sin(angle), math.cos(angle))


def quality_code(name):
    """One-hot code over QUALITIES. No chord gives all zeros."""
    code = [0.0] * len(QUALITIES)
    if name is not None:
        code[QUALITIES.index(name)] = 1.0
    return tuple(code)
