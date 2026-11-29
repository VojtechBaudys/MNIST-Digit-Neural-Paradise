"""Tests for extract_landmarks.py.

Run: python3 -m unittest discover -s scripts -p 'test_*.py'

They use a fake detector, so neither mediapipe nor a real model file is needed.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import struct
import sys
import tempfile
import unittest
import zlib
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parent))

import extract_landmarks as ex  # noqa: E402

SCRIPTS = Path(__file__).resolve().parent


def blank_png() -> bytes:
    """A valid 1x1 black PNG, built by hand (no Pillow)."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        crc = struct.pack(">I", zlib.crc32(body))
        return struct.pack(">I", len(data)) + body + crc

    header = struct.pack(">IIBBBBB", 1, 1, 8, 0, 0, 0, 0)
    pixels = zlib.compress(b"\x00\x00")
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", pixels)
        + chunk(b"IEND", b"")
    )


@dataclass
class Point:
    x: float
    y: float
    z: float


@dataclass
class Category:
    category_name: str
    score: float


@dataclass
class FakeResult:
    hand_landmarks: list[list[Point]]
    hand_world_landmarks: list[list[Point]]
    handedness: list[list[Category]]


def hand(offset: float) -> list[Point]:
    return [Point(offset + i, offset + 2 * i, offset - i) for i in range(21)]


def fake_detector(path: Path) -> FakeResult | None:
    """No hand in files named 'empty*', a left hand in '*left*', else right."""
    if path.name.startswith("empty"):
        return FakeResult([], [], [])
    side = "Left" if "left" in path.name else "Right"
    return FakeResult([hand(0.5)], [hand(0.01)], [[Category(side, 0.9)]])


class ParseSignerLabelTest(unittest.TestCase):
    def test_default_layout(self) -> None:
        self.assertEqual(
            ex.parse_signer_label(PurePosixPath("person1/A/0001.jpg")),
            ("person1", "A"),
        )

    def test_default_layout_rejects_other_depths(self) -> None:
        self.assertIsNone(ex.parse_signer_label(PurePosixPath("A/0001.jpg")))
        deep = PurePosixPath("x/person1/A/0001.jpg")
        self.assertIsNone(ex.parse_signer_label(deep))

    def test_pattern_override(self) -> None:
        pattern = ex.compile_pattern(
            r"(?P<signer>Person\d+)-(?P<label>[A-Za-z])-"
        )
        frame = PurePosixPath("frames/Person3-b-2-17.jpg")
        other = PurePosixPath("frames/other.jpg")
        self.assertEqual(
            ex.parse_signer_label(frame, pattern), ("Person3", "b")
        )
        self.assertIsNone(ex.parse_signer_label(other, pattern))

    def test_pattern_needs_named_groups(self) -> None:
        with self.assertRaises(ValueError):
            ex.compile_pattern(r"(?P<signer>\w+)/(\w)/")
        with self.assertRaises(re.error):
            ex.compile_pattern(r"(?P<signer>")


class VerifyModelTest(unittest.TestCase):
    def test_pinned_hash_matches_fetch_script(self) -> None:
        fetch = (SCRIPTS / "fetch-mediapipe.mjs").read_text(encoding="utf-8")
        match = re.search(r"MODEL_SHA256 = '([0-9a-f]{64})'", fetch)
        self.assertIsNotNone(match)
        assert match is not None
        self.assertEqual(match.group(1), ex.MODEL_SHA256)

    def test_accepts_matching_and_rejects_other_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "hand_landmarker.task"
            model.write_bytes(b"not really a model")
            expected = hashlib.sha256(b"not really a model").hexdigest()
            ex.verify_model(model, expected)
            with self.assertRaises(ex.ModelCheckError):
                ex.verify_model(model)  # the pinned hash
            with self.assertRaises(ex.ModelCheckError):
                ex.verify_model(Path(tmp) / "missing.task", expected)

    def test_main_refuses_wrong_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "frames"
            root.mkdir()
            model = Path(tmp) / "hand_landmarker.task"
            model.write_bytes(b"wrong")
            out = Path(tmp) / "out.jsonl"
            code = ex.main([str(root), str(out), "--model", str(model)])
            self.assertEqual(code, 1)
            self.assertFalse(out.exists())


class ExtractTest(unittest.TestCase):
    def test_writes_one_line_per_detected_hand(self) -> None:
        png = blank_png()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = [
                "s1/A/0001.png",
                "s1/A/0002_left.png",
                "s1/B/empty.png",
                "s2/none/0001.jpg",
                "s2/notes.txt",
                "stray.png",
            ]
            for name in files:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(png)

            out = io.StringIO()
            stats = ex.extract(root, out, fake_detector)

        lines = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual(stats.images, 4)
        self.assertEqual(stats.written, 3)
        self.assertEqual(stats.no_hand, 1)
        # stray.png is too shallow; notes.txt is not an image at all.
        self.assertEqual(stats.unmatched, 1)
        self.assertEqual(stats.per_label, {"A": 2, "none": 1})

        self.assertEqual(
            [line["file"] for line in lines],
            ["s1/A/0001.png", "s1/A/0002_left.png", "s2/none/0001.jpg"],
        )
        first = lines[0]
        self.assertEqual(
            set(first),
            {"file", "signer", "label", "handedness", "world", "image"},
        )
        self.assertEqual(
            (first["signer"], first["label"], first["handedness"]),
            ("s1", "A", "Right"),
        )
        self.assertEqual(lines[1]["handedness"], "Left")
        self.assertEqual(len(first["world"]), 21)
        self.assertEqual(len(first["image"]), 21)
        self.assertEqual(first["world"][2], [0.01 + 2, 0.01 + 4, 0.01 - 2])
        self.assertEqual(first["image"][0], [0.5, 0.5, 0.5])

    def test_result_without_hand_is_skipped(self) -> None:
        self.assertIsNone(ex.result_to_record(None, "f", "s", "A"))
        few = hand(0)[:5]
        short = FakeResult([few], [few], [[Category("Right", 1)]])
        self.assertIsNone(ex.result_to_record(short, "f", "s", "A"))


if __name__ == "__main__":
    unittest.main()
