"""Encode one MIDI file and save its feature matrix, column names and metadata.

Usage:
    python examples/run_midi.py path/to/piece.mid --out results/piece
    python examples/run_midi.py path/to/piece.mid --resolution 0.5 --max-seconds 120 --plot
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

# Allow running from a source checkout without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from midi_tse import MidiTimeSeriesEncoder  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Encode a MIDI file as a multivariate time series.")
    parser.add_argument("midi", help="path to a .mid or .midi file")
    parser.add_argument("--out", default="results", help="output folder (created if missing)")
    parser.add_argument("--resolution", type=float, default=0.25, help="grid step in quarter notes")
    parser.add_argument("--max-seconds", type=float, default=None, help="analyse only the first N seconds")
    parser.add_argument("--plot", action="store_true", help="show the channel plot (needs a display)")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    encoder = MidiTimeSeriesEncoder(
        args.midi, resolution=args.resolution, max_seconds=args.max_seconds
    )
    X, meta = encoder.encode_array()

    np.save(out / "features.npy", X)
    (out / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Matriz de características: T={meta['T']}, F={meta['F']}, voces={meta['voices']}")
    print(f"Pasos sin acorde: {meta['unlabelled_steps']}; acordes fuera del vocabulario: {meta['other_steps']}")
    print(f"Archivos escritos en: {out.resolve()}")

    if args.plot:
        encoder.encode()
        encoder.plot_channels(max_steps=min(500, meta["T"]))


if __name__ == "__main__":
    main()
