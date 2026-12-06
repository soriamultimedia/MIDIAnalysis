"""Turn a MIDI path, a PrettyMIDI object or a music21 score into the pair (pm, score)."""
import os
import tempfile

import music21
import pretty_midi


def _through_scratch_file(writer, reader):
    """Write a temporary .mid file, read it back, and delete it.

    The file is closed before it is read, which avoids the PermissionError
    that NamedTemporaryFile(delete=True) raises on Windows.
    """
    fd, path = tempfile.mkstemp(suffix=".mid")
    os.close(fd)
    try:
        writer(path)
        return reader(path)
    finally:
        os.remove(path)


def _write_score(score, path):
    mf = music21.midi.translate.streamToMidiFile(score)
    mf.open(path, "wb")
    mf.write()
    mf.close()


def load_source(source):
    """Return (pm, score) for any of the three accepted input types."""
    if isinstance(source, (str, os.PathLike)):
        path = os.fspath(source)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"No existe el archivo: {path}")
        return pretty_midi.PrettyMIDI(path), music21.converter.parse(path)

    if isinstance(source, pretty_midi.PrettyMIDI):
        score = _through_scratch_file(source.write, music21.converter.parse)
        return source, score

    if isinstance(source, music21.stream.Score):
        pm = _through_scratch_file(lambda p: _write_score(source, p), pretty_midi.PrettyMIDI)
        return pm, source

    raise TypeError("source debe ser ruta .mid, pretty_midi.PrettyMIDI o music21.stream.Score")
