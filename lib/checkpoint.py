"""Write a complete checkpoint before replacing the previous batch."""

from pathlib import Path
from tempfile import NamedTemporaryFile


def save_checkpoint(frame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            frame.to_pickle(stream)
            stream.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
