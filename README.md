# midi-tse

Symbolic music (MIDI) as a multivariate time series, for computational music analysis.

A score is read with `pretty_midi` and `music21`, placed on a regular grid measured in quarter notes, and turned into a feature matrix **X ∈ R^(T×F)**. The columns cover, per voice, the pitch, the onset duration and the rest state. They also cover, globally, the pitch-class summary, tempo, onset density, harmonic boundaries, and the chord root and quality.

The package implements the design of the `MidiTimeSeriesEncoder` reference implementation in the technical report *Symbolic music data as Multivariate Time Series for Computational Music Analysis* (E. Olivares Soria, IIMAS-UNAM). See [Differences from the reference implementation](#differences-from-the-reference-implementation).

## What it does

- Accepts a `.mid` path, a `pretty_midi.PrettyMIDI` object or a `music21` score.
- Converts seconds to quarter notes through the full tempo map, not an average tempo.
- Takes chord roots from `music21`'s `Chord.root()`, so no chord symbol is parsed as text.
- Encodes pitch classes and chord roots as circular (sin, cos) pairs, and chord quality as a one-hot vector over a fixed vocabulary.
- Counts the steps that have no chord and the steps whose sonority is not recognised, and reports both in the metadata.

## Installation

From a source checkout:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[test]"
# Optional, for encode() (torch tensor output):
pip install -e ".[torch]"
```

The pinned versions used for the tests are listed in `requirements.txt`.

## Tests

```bash
pytest
```

The suite uses small synthetic MIDI files written by `tests/helpers.py`, so each test has a known answer. It checks the chord labels, the tempo-map conversion, the encodings, the grid and the layout, and it confirms that temporary files are removed. Tests that need `torch` are skipped when it is not installed.

## Usage

Command line:

```bash
python examples/run_midi.py path/to/piece.mid --out results/piece
python examples/run_midi.py path/to/piece.mid --resolution 0.5 --max-seconds 120
```

Python:

```python
from midi_tse import MidiTimeSeriesEncoder

enc = MidiTimeSeriesEncoder("path/to/piece.mid", resolution=0.25)
X, meta = enc.encode_array()        # numpy float32, shape (T, F)
print(meta["columns"])              # name of every column
print(meta["unlabelled_steps"], meta["other_steps"])

tensor, meta = enc.encode()         # torch tensor (needs torch)
enc.plot_channels(max_steps=200)    # needs a display
```

## Outputs

`examples/run_midi.py` writes two files:

- `features.npy`: the matrix X, float32, shape (T, F).
- `metadata.json`: `T`, `F`, `voices`, `resolution`, the column names, the quality vocabulary, `unlabelled_steps`, `other_steps` and `total_quarters`.

## Channel layout

With V voices, F = 3V + 19 (the quality vocabulary has 12 entries).

| Columns | Range | Meaning |
|---|---|---|
| `v{v}_pitch` | [0, 1] | MIDI pitch / 127, held over the note span |
| `v{v}_dur` | [0, 1] | Duration in quarters / 4 (capped at 1), at the onset only |
| `v{v}_rest` | {0, 1} | 1 where voice v is silent |
| `pc_sin`, `pc_cos` | [−1, 1] | Most frequent onset pitch class, as a circular code; (0, 0) when there are no onsets |
| `tempo` | [0, 1] | (clip(bpm, 30, 240) − 30) / 210 |
| `dens` | [0, 1] | Onsets at the step / V, capped at 1 |
| `hb` | {0, 1} | 1 where a new harmonic event starts |
| `root_sin`, `root_cos` | [−1, 1] | Chord root, as a circular code; (0, 0) when there is no chord |
| `qual_*` | {0, 1} | One-hot over `maj, min, dim, aug, maj7, 7, min7, dim7, 9, maj9, min9, other`; all zeros when there is no chord |

Pitch classes are circular, so B and C are neighbours. A single pitch class is encoded as a point on the unit circle, and "no pitch" is kept apart from C.

## Configuration notes

- `resolution` is the grid step in quarter notes. The default is 0.25 (sixteenth notes).
- `max_seconds` clips the analysed window to `[0, max_seconds]`, as in the reference implementation.
- Harmonic labels hold until the next event. Steps before the first event have no chord.
- A sonority of one or two pitch classes that is not a known pattern is labelled `other`. This includes a single melody note heard without accompaniment. The `other_steps` count shows how often this happens, so check it before using the quality channels.
- Within one voice, overlapping notes overwrite each other. Use one voice per monophonic line when that matters.

## Differences from the reference implementation

Compared with the reference script, this package differs in the following points. The first two are needed for the current `music21` release:

- `Stream.flat` no longer exists in `music21` 10.x. The chordify step uses `flatten()`.
- `music21.midi.translate.midiFileFromStream` does not exist. The export uses `streamToMidiFile`.
- Chord root and quality come from `Chord.root()` and an interval lookup. The reference parsed chord-symbol strings, which failed for minor and seventh chords.
- The lookup dictionary is stored sorted, so the 9th-chord patterns can match.
- Unrecognised sonorities are labelled `other` and counted, not silently treated as major.
- Quarter positions use the tempo map (`pretty_midi.time_to_tick`), not an average tempo.
- Pitch classes and roots are circular codes, and quality is one-hot over a fixed vocabulary. The reference used scaled integers, so a quality index depended on the other chords in the same piece.
- `tempo` covers its full [0, 1] range, and `dens` is capped at 1.
- Duration is scaled by a whole note instead of the total piece length.
- Steps before the first chord do not receive the first chord's label.
- Notes shorter than one grid step are kept.
- Chordify runs once per encode.
- Temporary MIDI files are closed before they are read and then deleted, which also works on Windows.
- The script has no personal input paths.
- A piece with no chords is encoded with zeros in the chord channels and a warning, instead of raising an error.

## Status and limits

- Version 1.0.0. The tests pass on the versions listed in `requirements.txt`.
- The pipeline has been run on synthetic files only. The example piece (`BRAND1.MID`) is not included, so the code has not been checked against reference outputs.
- There is no corpus and no evaluation. The report's validation protocol (visual inspection, round trips, chord-label checks against a reference analysis, unit tests) is only partly covered here: the unit tests exist, but there are no reference annotations.
- Polyphonic voices are still represented by one scalar pitch per step. See the report's Section 6 for options.
- Chord labels from chordified sonorities change quickly when non-chord tones are present. Smoothing or a tactus-level grid is recommended before using them as learning features.

## Layout

```
src/midi_tse/
    chords.py      quality patterns, chord labels from music21
    timegrid.py    seconds -> quarters through the tempo map; grid alignment
    channels.py    column layout and value encodings
    sources.py     path / PrettyMIDI / music21 input handling
    encoder.py     MidiTimeSeriesEncoder
tests/             synthetic-MIDI tests (pytest)
examples/run_midi.py
```

## Citation

If you use this code, cite the technical report and the libraries it depends on:

- Cuthbert, M. S., & Ariza, C. (2010). music21: A Toolkit for Computer-Aided Musicology and Symbolic Music Data. ISMIR.
- Raffel, C., & Ellis, D. P. W. (2014). Intuitive Analysis, Creation and Manipulation of MIDI Data with pretty_midi. ISMIR Late-Breaking/Demo.

## Repository

[URL del repositorio pendiente de confirmar]

## License

To be decided by the author.
