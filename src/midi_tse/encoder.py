"""MidiTimeSeriesEncoder: a symbolic score as a multivariate time series (T x F)."""
import logging
from collections import Counter

import numpy as np

from . import channels as ch
from .chords import QUALITIES, chord_events
from .sources import load_source
from .timegrid import grid_length, label_index, quarter_position

log = logging.getLogger(__name__)

DEFAULT_TEMPO = 120.0


class MidiTimeSeriesEncoder:
    """Encode a score as X with one row per grid step of `resolution` quarter notes."""

    def __init__(self, source, *, resolution=0.25, max_seconds=None):
        if resolution <= 0:
            raise ValueError("resolution debe ser positiva (en negras)")
        self.resolution = float(resolution)
        self.max_seconds = max_seconds
        self.pm, self.score = load_source(source)
        self.ts_tensor = None
        self.metadata = None

    def _kept(self, start):
        return self.max_seconds is None or start <= self.max_seconds

    def encode_array(self):
        """Return (X, metadata). X is a float32 array of shape (T, F)."""
        pm, res = self.pm, self.resolution
        instruments = [inst for inst in pm.instruments if not inst.is_drum]
        V = len(instruments)
        names = ch.column_names(V)
        col = {name: i for i, name in enumerate(names)}

        # The piece end counts every note, and max_seconds then clips it, as the
        # window [0, max_seconds] of the piece.
        end_s = max((n.end for inst in instruments for n in inst.notes), default=1.0)
        if self.max_seconds is not None:
            end_s = min(end_s, self.max_seconds)
        total_q = quarter_position(pm, end_s)
        T = grid_length(total_q, res)
        grid_q = np.arange(T) * res
        X = np.zeros((T, len(names)), dtype=np.float32)

        # Harmonic events come from one chordify pass. Each step then holds the
        # most recent label, and steps before the first event stay unlabelled.
        events = chord_events(self.score)
        if not events:
            log.warning("Sin eventos armónicos: los canales de acorde quedan en cero.")
        ev_q = np.array([e[0] for e in events], dtype=float)
        idx = label_index(ev_q, grid_q)
        root_at = [events[i][1] if i >= 0 else None for i in idx]
        qual_at = [events[i][2] if i >= 0 else None for i in idx]

        # Voices: pitch holds over the note span, duration sits at the onset,
        # and rest marks the steps where the voice is silent.
        onset_pcs = {}
        for v, inst in enumerate(instruments):
            pcol, dcol, rcol = col[f"v{v}_pitch"], col[f"v{v}_dur"], col[f"v{v}_rest"]
            active = np.zeros(T, dtype=bool)
            for n in inst.notes:
                if not self._kept(n.start):
                    continue
                q_on = quarter_position(pm, n.start)
                q_off = quarter_position(pm, n.end)
                t0 = int(round(q_on / res))
                if not 0 <= t0 < T:
                    continue
                # A note always fills at least one step, so short notes are kept.
                t1 = min(T, max(int(round(q_off / res)), t0 + 1))
                X[t0:t1, pcol] = n.pitch / 127.0
                X[t0, dcol] = ch.duration_norm(q_off - q_on)
                active[t0:t1] = True
                onset_pcs.setdefault(t0, []).append(n.pitch % 12)
            X[~active, rcol] = 1.0

        # Pitch-class summary and density, per step.
        for t in range(T):
            pcs = onset_pcs.get(t, [])
            counts = Counter(pcs)
            # Most frequent pitch class; ties go to the lowest one.
            pc = max(counts, key=lambda p: (counts[p], -p)) if counts else None
            X[t, col["pc_sin"]], X[t, col["pc_cos"]] = ch.pitch_class_code(pc)
            X[t, col["dens"]] = ch.density(len(pcs), V)

        # Tempo follows the tempo map: each step is converted to seconds first.
        tempo_times, tempo_bpms = pm.get_tempo_changes()
        if len(tempo_bpms) == 0:
            tempo_times, tempo_bpms = np.array([0.0]), np.array([DEFAULT_TEMPO])
        # pretty_midi takes integer ticks; rounding moves a step by less than one tick.
        secs = np.array([pm.tick_to_time(int(round(q * pm.resolution))) for q in grid_q])
        tempo_idx = np.clip(
            np.searchsorted(tempo_times, secs, side="right") - 1, 0, len(tempo_bpms) - 1
        )
        X[:, col["tempo"]] = [ch.tempo_norm(tempo_bpms[i]) for i in tempo_idx]

        # Harmonic boundaries mark the step where each new event starts.
        for q in ev_q:
            t = int(round(q / res))
            if 0 <= t < T:
                X[t, col["hb"]] = 1.0

        qual_cols = [col[f"qual_{q}"] for q in QUALITIES]
        for t in range(T):
            X[t, col["root_sin"]], X[t, col["root_cos"]] = ch.pitch_class_code(root_at[t])
            X[t, qual_cols] = ch.quality_code(qual_at[t])

        meta = {
            "resolution": res,
            "T": int(T),
            "F": int(X.shape[1]),
            "voices": V,
            "columns": names,
            "quality_vocabulary": list(QUALITIES),
            "unlabelled_steps": int(sum(1 for q in qual_at if q is None)),
            "other_steps": int(sum(1 for q in qual_at if q == "other")),
            "total_quarters": float(total_q),
        }
        return X, meta

    def encode(self):
        """Return (torch tensor of shape (T, F), metadata)."""
        import torch

        X, meta = self.encode_array()
        self.ts_tensor = torch.from_numpy(X)
        self.metadata = meta
        log.info("Codificación completada. Tensor (T, F) = %s", tuple(self.ts_tensor.shape))
        return self.ts_tensor, meta

    def plot_channels(self, max_steps=200, voice_for_rest=0):
        """Plot the pitch class, the chord root and quality, and one voice's rest."""
        import matplotlib.pyplot as plt

        if self.ts_tensor is None or self.metadata is None:
            raise RuntimeError("Debes ejecutar encode() antes de plot_channels().")
        names = self.metadata["columns"]
        V = self.metadata["voices"]
        if not 0 <= voice_for_rest < max(1, V):
            raise ValueError(f"voice_for_rest={voice_for_rest} fuera de rango [0, {max(0, V - 1)}].")

        data = self.ts_tensor[:max_steps].numpy()
        c = {name: data[:, i] for i, name in enumerate(names)}

        def angle_to_pc(s, co):
            pc = np.mod(np.arctan2(s, co), 2 * np.pi) * 12 / (2 * np.pi)
            return np.where((s == 0) & (co == 0), np.nan, pc)

        pc = angle_to_pc(c["pc_sin"], c["pc_cos"])
        root = angle_to_pc(c["root_sin"], c["root_cos"])
        qual_idx = [names.index(f"qual_{q}") for q in QUALITIES]
        qmat = data[:, qual_idx]
        qual = np.where(qmat.any(axis=1), qmat.argmax(axis=1), np.nan)

        fig, ax = plt.subplots(3, 1, figsize=(9, 6), sharex=True)
        ax[0].plot(pc, label="pitch class (0..11)")
        ax[0].set_ylabel("PC")
        ax[0].legend()
        ax[1].plot(root, label="chord root (pc)")
        ax[1].plot(qual, label="quality index")
        ax[1].set_ylabel("Chord")
        ax[1].legend()
        ax[2].plot(c[f"v{voice_for_rest}_rest"], label=f"voice {voice_for_rest} rest")
        ax[2].set_ylabel("Rest")
        ax[2].set_xlabel("step")
        ax[2].legend()
        plt.tight_layout()
        plt.show()
