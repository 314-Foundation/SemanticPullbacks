import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import run_rebuttal
from lib.checkpoint import save_checkpoint


class RebuttalTests(unittest.TestCase):
    def test_interrupted_write(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "scores.pkl"
            path.write_bytes(b"first batch")
            frame = Mock()
            frame.to_pickle.side_effect = OSError("disk full")
            with self.assertRaises(OSError):
                save_checkpoint(frame, path)
            self.assertEqual(path.read_bytes(), b"first batch")

    def test_queue_and_retry(self):
        # Launch real child processes with tiny stand-ins for the GPU scripts.
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "results"
            launcher = root / "run_rebuttal.py"
            launcher.write_bytes(Path(run_rebuttal.__file__).read_bytes())
            jobs = list(run_rebuttal.jobs(100, 20))
            self.assertEqual(len(jobs), 14)
            for _, script, _, _ in jobs:
                (root / script).write_text("""
import sys
from pathlib import Path
args = sys.argv
prefix = args[args.index('--output_file') + 1]
if '--model_name' in args:
    prefix += '_model_name=' + args[args.index('--model_name') + 1]
Path(prefix + '.pkl').write_bytes(b'checkpoint')
if 'pvt_components' in prefix and not Path('retry').exists():
    sys.exit(42)
""")
            cmd = [sys.executable, str(launcher), "--out", str(out)]
            first = subprocess.run(cmd, capture_output=True)
            self.assertEqual(first.returncode, 1)
            self.assertIn("FAILED pvt", (out / "run.log").read_text())
            self.assertEqual(len(list(out.glob("*.done"))), 13)
            self.assertFalse((out / "pvt_components.pkl").exists())
            partial = next(out.glob("attempts/pvt-*/*.pkl"))
            (root / "retry").touch()
            subprocess.run(cmd, capture_output=True, check=True)
            self.assertTrue(partial.exists())
            self.assertEqual(len(list(out.glob("*.pkl"))), 14)
            self.assertEqual(len(list(out.glob("attempts/*"))), 15)
