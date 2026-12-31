"""Adversarial delivery fixtures. Provenance: written here for om-ple, 2026-12-30."""
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import warnings
import zipfile

CHECK = Path(__file__).resolve().parents[3] / "crates/om-ple/src/py/deliverable.py"


def archive(*pairs):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as z, warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for path, data in pairs:
            z.writestr(path, data)
    return stream.getvalue()


class Delivery(unittest.TestCase):
    def inspect(self, raw, *names):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "delivery.zip"
            path.write_bytes(raw)
            return subprocess.check_output(
                [sys.executable, "-I", "-S", CHECK, "inspect", path, *names], text=True
            ).strip()

    def test_crc_with_intact_footer(self):
        raw = archive(("result.json", '{"kW":5.5}'))
        self.assertTrue(self.inspect(raw).startswith("ok "))
        damaged = raw.replace(b"5.5", b"4.0")
        self.assertEqual(raw[-22:], damaged[-22:])
        self.assertIn("CRC", self.inspect(damaged))

    def test_ambiguous_or_broken(self):
        for pairs in [
            [("../outside", "x")], [("a", "x"), ("a", "y")],
            [("data.json", '{"x":1,"x":2}')], [("script.py", "return 1")],
            [("data.jsonl", "1\nNaN")], [("inner.zip", archive(("a.json", "{")))],
            [("data.xlsx", archive(("xl/workbook.xml", "<book/>")))],
        ]:
            with self.subTest(pairs=pairs):
                self.assertTrue(self.inspect(archive(*pairs)).startswith("broken "))

    def test_cad_faults_in_zip_with_valid_crc(self):
        import struct
        mesh = bytes(80) + struct.pack("<I12fH", 1, *range(12), 0)
        self.assertTrue(self.inspect(archive(("a.stl", mesh))).startswith("ok "))
        for name, data in [
            ("a.stl", mesh[:-1]),
            ("b.stl", mesh[:84]+struct.pack("<f",float("nan"))+mesh[88:]),
            ("c.step", b"ISO-10303-21;HEADER;ENDSEC;DATA;"),
        ]:
            self.assertTrue(self.inspect(archive((name, data))).startswith("broken "))

    def test_inventory_and_limits(self):
        raw = archive(("empty.csv", ""), ("real/data", "x"))
        self.assertIn("missing or empty", self.inspect(raw, "empty.csv"))
        self.assertTrue(self.inspect(raw, "real/").startswith("ok "))
        for _ in range(4):
            raw = archive(("next.zip", raw))
        self.assertTrue(self.inspect(raw).startswith("unknown Limit"))


if __name__ == "__main__":
    unittest.main()
