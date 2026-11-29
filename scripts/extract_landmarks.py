#!/usr/bin/env python3
"""Extract MediaPipe hand landmarks from a folder of still frames into JSONL.

Offline only: this script is never used by the web app. It is the first step of
the pretraining pipeline (extract_landmarks.py -> build-dataset.ts ->
pretrain.ts, see docs/DATA.md).

Expected input layout (one folder per signer, one sub-folder per label)::

    <root>/<signer>/<label>/<frame>.jpg|.jpeg|.png

for example ``data/raw/frames/person1/A/0001.jpg``. Datasets that are laid out
differently (ISL-HS included) must either be rearranged into this layout first,
or matched with ``--pattern``: a regular expression with the named groups
``signer`` and ``label`` that is searched in each frame's path relative to
``<root>`` (always with ``/`` separators), e.g.
``--pattern '(?P<signer>Person\\d+)-(?P<label>[A-Za-z])-'``. Check any pattern
against the real file names before running it on the whole dataset.

Output: one JSON object per line and per image with a detected hand::

    {"file": "person1/A/0001.jpg", "signer": "person1", "label": "A",
     "handedness": "Right",
     "world": [[x, y, z], ... 21], "image": [[x, y, z], ... 21]}

Images without a hand are counted and skipped. Labels are written as found;
build-dataset.ts maps them to class ids.

The detector is MediaPipe Tasks ``HandLandmarker`` in IMAGE mode with one hand,
loaded from the same ``hand_landmarker.task`` file that the web app uses
(``public/mediapipe/hand_landmarker.task``, written by
scripts/fetch-mediapipe.mjs). Its SHA-256 is checked against the pinned value
and the script refuses to run on any other file unless ``--skip-model-check``
is given.

Version note: the ``mediapipe`` Python package must run the same model version
as the web app, and its runtime should match the ``@mediapipe/tasks-vision``
version pinned in package.json as closely as possible, otherwise the landmark
distribution drifts between training and inference. A pinned suggestion lives
in scripts/requirements-extract.txt; check it against the web package before
extracting. ``mediapipe`` is imported lazily, so ``--help`` and the unit tests
work without it installed.

Handedness: MediaPipe labels assume an un-mirrored image, the same frames the
web app passes to it. Do not mirror the frames before extraction.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Protocol, TextIO

# Must match MODEL_SHA256 in scripts/fetch-mediapipe.mjs (float16/1).
MODEL_SHA256 = (
    "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"
)
DEFAULT_MODEL = Path("public/mediapipe/hand_landmarker.task")
IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png"})
NUM_LANDMARKS = 21


class LandmarkLike(Protocol):
    x: float
    y: float
    z: float


class CategoryLike(Protocol):
    category_name: str
    score: float


class ResultLike(Protocol):
    """The subset of MediaPipe's ``HandLandmarkerResult`` that is used here."""

    hand_landmarks: Sequence[Sequence[LandmarkLike]]
    hand_world_landmarks: Sequence[Sequence[LandmarkLike]]
    handedness: Sequence[Sequence[CategoryLike]]


# Takes an image path, returns a result-like object (or None: nothing found).
Detector = Callable[[Path], ResultLike | None]


class ModelCheckError(RuntimeError):
    """The model file is missing or is not the pinned hand_landmarker.task."""


@dataclass
class Stats:
    images: int = 0
    written: int = 0
    no_hand: int = 0
    unmatched: int = 0
    per_label: dict[str, int] = field(default_factory=dict)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_model(path: Path, expected: str = MODEL_SHA256) -> None:
    """Raise ModelCheckError unless ``path`` exists with the pinned hash."""
    if not path.is_file():
        raise ModelCheckError(
            f"model not found: {path} (run `npm install` to fetch it)"
        )
    actual = sha256_file(path)
    if actual != expected:
        raise ModelCheckError(
            f"model checksum mismatch for {path}: "
            f"expected {expected}, got {actual}"
        )


def parse_signer_label(
    rel_path: PurePosixPath, pattern: re.Pattern[str] | None = None
) -> tuple[str, str] | None:
    """Return (signer, label) for a frame path relative to the dataset root.

    Without ``pattern`` the path must be exactly ``<signer>/<label>/<file>``.
    With ``pattern`` it is searched in the whole relative path and must define
    the named groups ``signer`` and ``label``. Returns None if nothing matches.
    """
    if pattern is not None:
        match = pattern.search(rel_path.as_posix())
        if match is None:
            return None
        signer, label = match.group("signer"), match.group("label")
    else:
        if len(rel_path.parts) != 3:
            return None
        signer, label = rel_path.parts[0], rel_path.parts[1]
    if not signer or not label:
        return None
    return signer, label


def compile_pattern(text: str) -> re.Pattern[str]:
    pattern = re.compile(text)
    missing = {"signer", "label"} - set(pattern.groupindex)
    if missing:
        raise ValueError(
            f"--pattern needs the named groups {sorted(missing)}, "
            "e.g. (?P<signer>...)"
        )
    return pattern


def iter_images(root: Path) -> Iterator[Path]:
    """All images under ``root``, sorted so consecutive frames stay close."""
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            yield path


def _triples(points: Sequence[LandmarkLike]) -> list[list[float]]:
    return [[float(p.x), float(p.y), float(p.z)] for p in points]


def result_to_record(
    result: ResultLike | None, file: str, signer: str, label: str
) -> dict[str, object] | None:
    """Turn the first detected hand into a JSONL record (None if no hand)."""
    if result is None:
        return None
    if not result.hand_landmarks or not result.hand_world_landmarks:
        return None
    image = result.hand_landmarks[0]
    world = result.hand_world_landmarks[0]
    if len(image) != NUM_LANDMARKS or len(world) != NUM_LANDMARKS:
        return None
    categories = result.handedness[0] if result.handedness else []
    handedness = categories[0].category_name if categories else "Right"
    if handedness not in ("Left", "Right"):
        return None
    return {
        "file": file,
        "signer": signer,
        "label": label,
        "handedness": handedness,
        "world": _triples(world),
        "image": _triples(image),
    }


def extract(
    root: Path,
    out: TextIO,
    detector: Detector,
    pattern: re.Pattern[str] | None = None,
) -> Stats:
    """Run ``detector`` on each image in ``root``, write JSONL to ``out``."""
    stats = Stats()
    for path in iter_images(root):
        rel = PurePosixPath(path.relative_to(root).as_posix())
        parsed = parse_signer_label(rel, pattern)
        if parsed is None:
            stats.unmatched += 1
            continue
        signer, label = parsed
        stats.images += 1
        file = rel.as_posix()
        record = result_to_record(detector(path), file, signer, label)
        if record is None:
            stats.no_hand += 1
            continue
        out.write(json.dumps(record, separators=(",", ":")) + "\n")
        stats.written += 1
        stats.per_label[label] = stats.per_label.get(label, 0) + 1
    return stats


def mediapipe_detector(model_path: Path) -> Detector:
    """HandLandmarker in IMAGE mode, one hand. Imports mediapipe lazily."""
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=1,
    )
    landmarker = vision.HandLandmarker.create_from_options(options)

    def detect(path: Path) -> ResultLike | None:
        image = mp.Image.create_from_file(str(path))
        result: ResultLike = landmarker.detect(image)
        return result

    return detect


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Extract MediaPipe hand landmarks from "
            "<root>/<signer>/<label>/*.jpg|png into JSONL "
            "(one line per image with a detected hand)."
        )
    )
    parser.add_argument("root", type=Path, help="dataset root folder")
    parser.add_argument("out", type=Path, help="output .jsonl file")
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL,
        help=(
            "hand_landmarker.task used by the web app "
            f"(default: {DEFAULT_MODEL})"
        ),
    )
    parser.add_argument(
        "--skip-model-check",
        action="store_true",
        help=(
            "do not verify the model's SHA-256 "
            "(results may not match the web app)"
        ),
    )
    parser.add_argument(
        "--pattern",
        help=(
            "regex with named groups 'signer' and 'label', searched in each "
            "relative path, instead of the <signer>/<label>/<file> layout"
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        pattern = compile_pattern(args.pattern) if args.pattern else None
    except (re.error, ValueError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    if not args.root.is_dir():
        print(f"error: not a directory: {args.root}", file=sys.stderr)
        return 2
    if args.skip_model_check:
        print("warning: model checksum not verified", file=sys.stderr)
    else:
        try:
            verify_model(args.model)
        except ModelCheckError as err:
            print(f"error: {err}", file=sys.stderr)
            return 1

    detector = mediapipe_detector(args.model)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as out:
        stats = extract(args.root, out, detector, pattern)

    print(
        f"{stats.images} images: {stats.written} written, "
        f"{stats.no_hand} without a hand; "
        f"{stats.unmatched} files did not match the layout"
    )
    for label in sorted(stats.per_label):
        print(f"  {label}: {stats.per_label[label]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
