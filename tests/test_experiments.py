import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ml import experiments


class ExperimentLogTest(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.log = Path(directory) / "experiments.csv"
        self.log.write_text("id,date,status,duration_s,notes\n")
        self.enterContext(patch.object(experiments, "LOG", self.log))

    def test_failure_without_notes_preserves_exception(self):
        original = ValueError("invalid input")
        with self.assertRaises(ValueError) as caught:
            with experiments.experiment():
                raise original
        self.assertIs(caught.exception, original)
        with self.log.open(newline="") as stream:
            row, = csv.DictReader(stream)
        self.assertEqual(row["status"], "FAILED")
        self.assertEqual(row["notes"], "ValueError")

    def test_keyboard_interrupt(self):
        with self.assertRaises(KeyboardInterrupt):
            with experiments.experiment(notes="pilot"):
                raise KeyboardInterrupt
        with self.log.open(newline="") as stream:
            row, = csv.DictReader(stream)
        self.assertEqual(row["status"], "INTERRUPTED")
        self.assertEqual(row["notes"], "pilot / KeyboardInterrupt")
