"""Write tiny synthetic MIDI files, so every test runs on a known score."""
from pathlib import Path

import mido
import pretty_midi


def write_midi(path, notes, tempo_map=((0, 120.0),), ppq=480):
    """Write a one-track MIDI file.

    notes: (pitch, start_tick, end_tick) or (pitch, start_tick, end_tick, channel)
    tempo_map: (tick, bpm) pairs; the first one must sit at tick 0.
    """
    mid = mido.MidiFile(ticks_per_beat=ppq)
    track = mido.MidiTrack()
    mid.tracks.append(track)

    events = []
    for tick, bpm in tempo_map:
        events.append((tick, 0, mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm))))
    for note in notes:
        pitch, start, end = note[:3]
        channel = note[3] if len(note) > 3 else 0
        events.append((start, 2, mido.Message("note_on", channel=channel, note=pitch, velocity=90)))
        events.append((end, 1, mido.Message("note_off", channel=channel, note=pitch, velocity=0)))

    events.sort(key=lambda e: (e[0], e[1]))
    last = 0
    for tick, _, msg in events:
        msg.time = tick - last
        track.append(msg)
        last = tick

    mid.save(str(path))
    return Path(path)


def load_pm(path):
    return pretty_midi.PrettyMIDI(str(path))
