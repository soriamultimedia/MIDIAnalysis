"""Time base: seconds to quarter notes through the full tempo map, and grid alignment."""
import math

import numpy as np


def quarter_position(pm, seconds):
    """Position in quarter notes of an instant, using every tempo change.

    pretty_midi converts seconds to MIDI ticks through the tempo map, and the
    resolution is the number of ticks per quarter note.
    """
    return float(pm.time_to_tick(seconds)) / float(pm.resolution)


def grid_length(total_quarters, resolution):
    """Number of grid steps needed to cover a piece of the given length."""
    return max(1, int(math.ceil(total_quarters / resolution - 1e-9)))


def label_index(event_q, grid_q):
    """Index of the last event at or before each grid step, or -1 before the first.

    This holds the most recent label until the next event. It never copies the
    first label backwards to steps that come before it.
    """
    event_q = np.asarray(event_q, dtype=float)
    grid_q = np.asarray(grid_q, dtype=float)
    return np.searchsorted(event_q, grid_q, side="right") - 1
