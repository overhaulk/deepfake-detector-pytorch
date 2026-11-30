from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from audit_splits import audit


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        for idx, split in enumerate(("train", "val", "test")):
            for label in ("fake", "real"):
                directory = self.root/split/label
                directory.mkdir(parents=True)
                (directory/f"{idx}_1.png").write_bytes(f"{idx}-{label}".encode())

    def test_original_sequence_is_unit_of_count(self):
        (self.root/"test/fake/2_2.png").write_bytes(b"another frame")
        self.assertIn(("test", "fake", 2, 1), audit(self.root))

    def test_rejects_split_sequence(self):
        (self.root/"test/fake/0_2.png").write_bytes(b"leak")
        with self.assertRaisesRegex(ValueError, "Sequence overlaps"):
            audit(self.root)

    def test_rejects_renamed_frame(self):
        (self.root/"test/fake/2_2.png").write_bytes(b"0-fake")
        with self.assertRaisesRegex(ValueError, "Identical frame"):
            audit(self.root)
