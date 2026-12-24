"""
MOT annotation loader for BlindAssistv2 evaluation.

Parses MOT 1.1 ground-truth (or MOT-format prediction) files into a
structured `MOTSequence` that `evaluator.py` can consume directly.

Supported sources
-----------------
- A ZIP archive containing ``gt/gt.txt`` and (optionally) ``gt/labels.txt``
  — the layout produced by the CVAT MOT export.
- A standalone ``gt.txt`` on disk, plus an optional ``labels.txt``.

The 9-column MOT 1.1 line format is::

    frame, track_id, x, y, width, height, not_ignored, class_id, visibility

Design choices
--------------
- Frame numbers and track IDs are preserved verbatim from the source file.
  The loader never re-bases frames to 0 or 1. MOT 1.1 is nominally
  1-based, but this loader also accepts 0-based files without complaint
  because a few tools emit them.
- ``not_ignored`` is stored as a ``bool``. ``True`` corresponds to MOT
  column 7 == 1 ("consider this annotation"); ``False`` corresponds to
  MOT column 7 == 0 ("ignore this annotation"). Ignore regions are not
  discarded — the evaluator decides how to use them.
- ``visibility`` is preserved verbatim. MOT 1.1 normally places it in
  ``[0, 1]``, but some tools export percentages (0–100) or per-track
  visibility scores, and the loader does not enforce that range.
- Widths and heights must be strictly positive; zero-size or negative
  boxes are rejected as malformed.
- Frames with zero annotations are not stored as empty keys in
  ``annotations_by_frame``. ``annotations_in_frame(n)`` returns ``[]``
  for them, and ``iterate_frames(include_empty=True)`` yields them
  explicitly if needed.

Out of scope (deliberately)
---------------------------
- Matching algorithms and evaluation metrics.
- Prediction file formats other than MOT 1.1. The prediction-side loader
  should convert its own format into ``MOTAnnotation`` objects and reuse
  ``_build_sequence`` (or simply construct a ``MOTSequence`` manually).
- Automatic frame-count inference from the video. The ``frame_count``
  field must be supplied by the caller when known, because frames with
  no annotations are common and legitimate.

Example usage
-------------
::

    from backend.evaluation.mot_loader import load_mot_from_zip

    gt = load_mot_from_zip("advio-22-ground-truth.zip", frame_count=2640)
    print(gt)
    # MOTSequence(annotations=11709, frames=2569, tracks=209,
    #             classes=1, source='advio-22-ground-truth.zip')

    for frame, anns in gt.iterate_frames(include_empty=True):
        ...

    kept = [a for a in gt.annotations if a.not_ignored]
    tracks_at_frame_1 = gt.annotations_in_frame(1)
    anns_for_track_1  = gt.annotations_for_track(1)
"""

from __future__ import annotations

import math
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

__all__ = [
    "MOTFormatError",
    "MOTLoadError",
    "MOTAnnotation",
    "MOTSequence",
    "load_mot_from_zip",
    "load_mot_from_files",
    "parse_mot_text",
    "parse_labels_text",
]


PathLike = Union[str, Path]


# --------------------------------------------------------------------------- #
# Exceptions
# --------------------------------------------------------------------------- #

class MOTFormatError(ValueError):
    """Raised when a MOT annotation file is syntactically malformed."""


class MOTLoadError(RuntimeError):
    """Raised when a MOT file or archive cannot be opened or read."""


# --------------------------------------------------------------------------- #
# Data structures
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class MOTAnnotation:
    """A single MOT annotation row.

    Field semantics
    ---------------
    frame
        1-based (or, rarely, 0-based) frame index, preserved verbatim.
    track_id
        Non-negative integer track identifier, preserved verbatim.
    x, y
        Top-left corner of the bounding box, in image pixels.
    width, height
        Bounding-box dimensions, in image pixels. Guaranteed > 0 at
        construction time.
    not_ignored
        ``True`` when MOT column 7 == 1 (keep for evaluation);
        ``False`` when MOT column 7 == 0 (ignore region).
    class_id
        Non-negative class identifier; resolve via
        ``MOTSequence.class_mapping`` when labels are available.
    visibility
        Finite float, preserved verbatim. The MOT spec suggests [0, 1],
        but the loader does not enforce it.
    """

    frame: int
    track_id: int
    x: float
    y: float
    width: float
    height: float
    not_ignored: bool
    class_id: int
    visibility: float

    # ---- Convenience views ------------------------------------------ #

    @property
    def bbox(self) -> Tuple[float, float, float, float]:
        """Return ``(x, y, width, height)``."""
        return (self.x, self.y, self.width, self.height)

    @property
    def bbox_xyxy(self) -> Tuple[float, float, float, float]:
        """Return ``(x1, y1, x2, y2)``."""
        return (self.x, self.y, self.x + self.width, self.y + self.height)

    @property
    def area(self) -> float:
        """Return ``width * height`` (always positive)."""
        return self.width * self.height

    @property
    def ignored(self) -> bool:
        """Inverse of ``not_ignored``; provided for readability."""
        return not self.not_ignored

    def to_dict(self) -> Dict[str, Any]:
        """Return this annotation as a plain dict (useful for debugging)."""
        return {
            "frame": self.frame,
            "track_id": self.track_id,
            "x": self.x,
            "y": self.y,
            "width": self.width,
            "height": self.height,
            "not_ignored": self.not_ignored,
            "class_id": self.class_id,
            "visibility": self.visibility,
        }


@dataclass
class MOTSequence:
    """A parsed MOT sequence with multiple lookup views.

    Attributes
    ----------
    annotations
        Flat, sorted list of all annotations (sorted by
        ``(frame, track_id)``).
    annotations_by_frame
        Mapping ``frame -> list of annotations`` for every frame with
        at least one annotation. Frames without any annotations are
        absent from this dict; use ``annotations_in_frame(n)`` to fetch
        safely.
    annotations_by_track
        Mapping ``track_id -> list of annotations``.
    frames
        Sorted list of frames that have at least one annotation.
    track_ids
        Sorted list of unique track IDs.
    class_mapping
        Mapping ``class_id -> class name`` populated from ``labels.txt``
        when available, empty otherwise.
    num_annotations
        Total number of annotation rows (including ignored ones).
    frame_count
        Total number of frames in the underlying video, if the caller
        supplied it. ``None`` when unknown. Never inferred from the
        annotation data.
    source_path
        Original path the sequence was loaded from, for diagnostics.
    metadata
        Free-form dict for future use (e.g. dataset name, split, whether
        labels were actually loaded).
    """

    annotations: List[MOTAnnotation] = field(default_factory=list)
    annotations_by_frame: Dict[int, List[MOTAnnotation]] = field(
        default_factory=dict
    )
    annotations_by_track: Dict[int, List[MOTAnnotation]] = field(
        default_factory=dict
    )
    frames: List[int] = field(default_factory=list)
    track_ids: List[int] = field(default_factory=list)
    class_mapping: Dict[int, str] = field(default_factory=dict)
    num_annotations: int = 0
    frame_count: Optional[int] = None
    source_path: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    # ---- Convenience views ------------------------------------------ #

    def __len__(self) -> int:
        return self.num_annotations

    def __repr__(self) -> str:
        return (
            f"MOTSequence("
            f"annotations={self.num_annotations}, "
            f"frames={len(self.frames)}, "
            f"tracks={len(self.track_ids)}, "
            f"classes={len(self.class_mapping)}, "
            f"source={self.source_path!r})"
        )

    @property
    def min_frame(self) -> Optional[int]:
        """Smallest annotated frame, or ``None`` if the sequence is empty."""
        return self.frames[0] if self.frames else None

    @property
    def max_frame(self) -> Optional[int]:
        """Largest annotated frame, or ``None`` if the sequence is empty."""
        return self.frames[-1] if self.frames else None

    def annotations_in_frame(self, frame: int) -> List[MOTAnnotation]:
        """Return the annotations for ``frame``, or ``[]`` if none."""
        return self.annotations_by_frame.get(frame, [])

    def annotations_for_track(self, track_id: int) -> List[MOTAnnotation]:
        """Return all annotations for ``track_id``, or ``[]`` if none."""
        return self.annotations_by_track.get(track_id, [])

    def iterate_frames(
        self, include_empty: bool = False
    ) -> Iterator[Tuple[int, List[MOTAnnotation]]]:
        """Iterate over frames in ascending order.

        ``include_empty=False`` (default)
            Yield only frames with at least one annotation.
        ``include_empty=True``
            Yield every frame from ``min_frame`` to ``max_frame``,
            using an empty list for unannotated frames. Useful when an
            evaluator must account for missed detections on frames with
            zero ground-truth annotations.
        """
        if include_empty:
            lo = self.min_frame
            hi = self.max_frame
            if lo is None or hi is None:
                return
            for f in range(lo, hi + 1):
                yield f, self.annotations_in_frame(f)
        else:
            for f in self.frames:
                yield f, self.annotations_by_frame[f]

    def count_ignored(self) -> int:
        """Return the number of rows with ``not_ignored == False``."""
        return sum(1 for a in self.annotations if not a.not_ignored)

    def class_name(
        self, class_id: int, default: Optional[str] = None
    ) -> Optional[str]:
        """Return the label for ``class_id``, or ``default`` if unknown."""
        return self.class_mapping.get(class_id, default)


# --------------------------------------------------------------------------- #
# Low-level parsing helpers
# --------------------------------------------------------------------------- #

def _parse_int(value: str, name: str, line_num: int, source: str) -> int:
    """Parse a non-negative integer field. Also accepts ``"1.0"`` / ``"1e0"``."""
    s = value.strip()
    if not s:
        raise MOTFormatError(f"{source}:{line_num}: empty {name!r}")
    try:
        v = int(s)
    except ValueError:
        try:
            fv = float(s)
        except ValueError:
            raise MOTFormatError(
                f"{source}:{line_num}: {name!r} must be an integer, "
                f"got {value!r}"
            )
        if not math.isfinite(fv) or fv != int(fv):
            raise MOTFormatError(
                f"{source}:{line_num}: {name!r} must be an integer, "
                f"got {value!r}"
            )
        v = int(fv)
    if v < 0:
        raise MOTFormatError(
            f"{source}:{line_num}: {name!r} must be non-negative, got {v}"
        )
    return v


def _parse_float(
    value: str,
    name: str,
    line_num: int,
    source: str,
    *,
    strictly_positive: bool = False,
) -> float:
    """Parse a finite float. Optionally require strict positivity."""
    s = value.strip()
    if not s:
        raise MOTFormatError(f"{source}:{line_num}: empty {name!r}")
    try:
        v = float(s)
    except ValueError:
        raise MOTFormatError(
            f"{source}:{line_num}: {name!r} must be numeric, "
            f"got {value!r}"
        )
    if not math.isfinite(v):
        raise MOTFormatError(
            f"{source}:{line_num}: {name!r} must be finite, got {v}"
        )
    if strictly_positive and v <= 0.0:
        raise MOTFormatError(
            f"{source}:{line_num}: {name!r} must be strictly positive, "
            f"got {v}"
        )
    return v


def _parse_not_ignored(value: str, line_num: int, source: str) -> bool:
    """Parse MOT column 7: 1 -> keep, 0 -> ignore."""
    s = value.strip()
    if not s:
        raise MOTFormatError(
            f"{source}:{line_num}: empty 'not_ignored' field"
        )
    try:
        v = float(s)
    except ValueError:
        raise MOTFormatError(
            f"{source}:{line_num}: 'not_ignored' must be numeric (0 or 1), "
            f"got {value!r}"
        )
    if v == 1.0:
        return True
    if v == 0.0:
        return False
    raise MOTFormatError(
        f"{source}:{line_num}: 'not_ignored' must be 0 or 1, "
        f"got {value!r}"
    )


# --------------------------------------------------------------------------- #
# Public parsers
# --------------------------------------------------------------------------- #

def parse_mot_text(
    text: str, source_name: str = "<string>"
) -> List[MOTAnnotation]:
    """Parse a MOT 1.1 ``gt.txt`` payload into ``MOTAnnotation`` objects.

    Parameters
    ----------
    text
        Full file content, as a single string.
    source_name
        Identifier used in error messages, typically ``"<archive>:<path>"``
        or ``"<gt.txt path>"``.

    Returns
    -------
    List[MOTAnnotation]
        One entry per valid annotation row. Blank lines and ``#``-comment
        lines are skipped. Frames are not re-based and track IDs are not
        remapped.

    Raises
    ------
    MOTFormatError
        On any line with the wrong column count, a non-numeric field, a
        non-positive width or height, or a ``not_ignored`` value other
        than 0 or 1. The error message includes
        ``<source_name>:<line_number>: ...``.
    """
    annotations: List[MOTAnnotation] = []
    for line_num, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = [p.strip() for p in stripped.split(",")]
        if len(parts) != 9:
            raise MOTFormatError(
                f"{source_name}:{line_num}: expected 9 comma-separated "
                f"columns, got {len(parts)}: {raw!r}"
            )
        frame = _parse_int(parts[0], "frame", line_num, source_name)
        track_id = _parse_int(parts[1], "track_id", line_num, source_name)
        x = _parse_float(parts[2], "x", line_num, source_name)
        y = _parse_float(parts[3], "y", line_num, source_name)
        w = _parse_float(
            parts[4], "width", line_num, source_name, strictly_positive=True
        )
        h = _parse_float(
            parts[5], "height", line_num, source_name, strictly_positive=True
        )
        not_ignored = _parse_not_ignored(parts[6], line_num, source_name)
        class_id = _parse_int(parts[7], "class_id", line_num, source_name)
        visibility = _parse_float(parts[8], "visibility", line_num, source_name)
        annotations.append(MOTAnnotation(
            frame=frame,
            track_id=track_id,
            x=x, y=y, width=w, height=h,
            not_ignored=not_ignored,
            class_id=class_id,
            visibility=visibility,
        ))
    return annotations


def parse_labels_text(
    text: str, source_name: str = "<string>"
) -> Dict[int, str]:
    """Parse ``labels.txt`` into a ``class_id -> name`` mapping.

    Two layouts are supported:

    1. **Explicit**: every non-empty line is ``<id><sep><name>``, where
       ``<sep>`` is a comma, tab, or space::

           1,person
           2,car

    2. **Positional**: every non-empty line is a bare class name, and
       the class ID is the line's 1-based position among non-empty
       lines. This matches the standard CVAT MOT export::

           person
           car

    The two layouts cannot be mixed within a single file. If some lines
    are explicit and some are not, a ``MOTFormatError`` is raised so the
    ambiguity is surfaced rather than silently mis-resolved.

    Blank lines and ``#``-comment lines are ignored.
    """
    non_empty: List[Tuple[int, str]] = [
        (line_num, ln.strip())
        for line_num, ln in enumerate(text.splitlines(), start=1)
        if ln.strip() and not ln.strip().startswith("#")
    ]
    if not non_empty:
        return {}

    parsed = [_parse_explicit_label_line(line) for _, line in non_empty]
    all_explicit = all(p is not None for p in parsed)
    none_explicit = all(p is None for p in parsed)

    if all_explicit:
        result: Dict[int, str] = {}
        for (line_num, line), entry in zip(non_empty, parsed):
            assert entry is not None  # for type checkers
            cid, name = entry
            if cid in result:
                raise MOTFormatError(
                    f"{source_name}:{line_num}: duplicate class id "
                    f"{cid} in labels file"
                )
            result[cid] = name
        return result

    if none_explicit:
        return {
            pos: name
            for pos, (_, name) in enumerate(non_empty, start=1)
        }

    bad_lines = [
        (line_num, line)
        for (line_num, line), entry in zip(non_empty, parsed)
        if entry is None
    ]
    sample = [line for _, line in bad_lines[:3]]
    raise MOTFormatError(
        f"{source_name}: labels file mixes explicit '<id><sep><name>' "
        f"lines with bare-name lines. First non-explicit lines: {sample!r}"
    )


def _parse_explicit_label_line(line: str) -> Optional[Tuple[int, str]]:
    """Parse ``<int><sep><name>``; return ``None`` if the line isn't that form."""
    for sep in (",", "\t", " "):
        if sep in line:
            head, _, tail = line.partition(sep)
            head = head.strip()
            tail = tail.strip()
            if not head or not tail:
                return None
            try:
                cid = int(head)
            except ValueError:
                return None
            if cid < 0:
                return None
            return cid, tail
    return None


# --------------------------------------------------------------------------- #
# Public loaders
# --------------------------------------------------------------------------- #

def load_mot_from_zip(
    zip_path: PathLike,
    *,
    gt_path: str = "gt/gt.txt",
    labels_path: Optional[str] = "gt/labels.txt",
    encoding: str = "utf-8-sig",
    frame_count: Optional[int] = None,
    strict_labels: bool = False,
) -> MOTSequence:
    """Load a MOT sequence from a ZIP archive.

    Parameters
    ----------
    zip_path
        Path to the archive (typically a CVAT MOT export).
    gt_path
        Path of ``gt.txt`` inside the archive. Defaults to
        ``"gt/gt.txt"``. **Required** — a missing ``gt.txt`` raises
        ``MOTLoadError``.
    labels_path
        Path of ``labels.txt`` inside the archive. Defaults to
        ``"gt/labels.txt"``. Pass ``None`` to skip label loading.
    encoding
        Text encoding. Defaults to ``"utf-8-sig"``, which transparently
        handles plain UTF-8 and UTF-8 with a BOM.
    frame_count
        Optional total number of frames in the underlying video. Must
        be at least ``max_frame`` of the parsed annotations. Never
        inferred from the data.
    strict_labels
        When ``True``, a missing ``labels_path`` raises ``MOTLoadError``.
        When ``False`` (default), labels are optional and a missing
        file leaves ``class_mapping`` empty; the outcome is recorded in
        ``sequence.metadata["labels_loaded"]``.

    Raises
    ------
    MOTLoadError
        If the archive cannot be opened, ``gt_path`` is missing,
        ``strict_labels=True`` and ``labels_path`` is missing, or either
        file cannot be decoded with ``encoding``.
    MOTFormatError
        If any gt.txt row or labels.txt line is malformed, or if
        ``frame_count`` is smaller than the largest annotated frame.
    """
    zip_path = Path(zip_path)
    if not zip_path.is_file():
        raise MOTLoadError(f"ZIP archive not found: {zip_path}")

    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            names = set(zf.namelist())

            if gt_path not in names:
                sample = sorted(names)[:20]
                raise MOTLoadError(
                    f"{zip_path}: required file {gt_path!r} not found "
                    f"in archive. First entries: {sample}"
                )
            gt_bytes = zf.read(gt_path)

            labels_bytes: Optional[bytes] = None
            labels_loaded = False
            if labels_path is not None:
                if labels_path in names:
                    labels_bytes = zf.read(labels_path)
                    labels_loaded = True
                elif strict_labels:
                    raise MOTLoadError(
                        f"{zip_path}: labels file {labels_path!r} not "
                        f"found in archive (strict_labels=True)"
                    )
    except zipfile.BadZipFile as exc:
        raise MOTLoadError(
            f"{zip_path}: not a valid ZIP archive: {exc}"
        ) from exc

    try:
        gt_text = gt_bytes.decode(encoding)
    except UnicodeDecodeError as exc:
        raise MOTLoadError(
            f"{zip_path}:{gt_path}: cannot decode as {encoding}: {exc}"
        ) from exc

    annotations = parse_mot_text(
        gt_text, source_name=f"{zip_path.name}:{gt_path}"
    )

    class_mapping: Dict[int, str] = {}
    if labels_bytes is not None:
        try:
            labels_text = labels_bytes.decode(encoding)
        except UnicodeDecodeError as exc:
            raise MOTLoadError(
                f"{zip_path}:{labels_path}: cannot decode as "
                f"{encoding}: {exc}"
            ) from exc
        class_mapping = parse_labels_text(
            labels_text,
            source_name=f"{zip_path.name}:{labels_path}",
        )

    seq = _build_sequence(
        annotations=annotations,
        class_mapping=class_mapping,
        source_path=str(zip_path),
        frame_count=frame_count,
    )
    seq.metadata["labels_loaded"] = labels_loaded
    seq.metadata["labels_path"] = labels_path
    return seq


def load_mot_from_files(
    gt_path: PathLike,
    *,
    labels_path: Optional[PathLike] = None,
    encoding: str = "utf-8-sig",
    frame_count: Optional[int] = None,
) -> MOTSequence:
    """Load a MOT sequence from a standalone ``gt.txt`` (and optional ``labels.txt``).

    Parameters
    ----------
    gt_path
        Path to ``gt.txt``. Any extension is accepted; the file is read
        as text.
    labels_path
        Optional path to ``labels.txt``. If provided but missing, a
        ``MOTLoadError`` is raised — the caller explicitly asked for it.
        Pass ``None`` to skip label loading.
    encoding
        Text encoding. Defaults to ``"utf-8-sig"``.
    frame_count
        Optional total number of frames in the underlying video.

    Raises
    ------
    MOTLoadError
        If ``gt_path`` is missing, ``labels_path`` is given but missing,
        or either file cannot be decoded with ``encoding``.
    MOTFormatError
        If any gt.txt row or labels.txt line is malformed, or if
        ``frame_count`` is smaller than the largest annotated frame.
    """
    gt_path = Path(gt_path)
    if not gt_path.is_file():
        raise MOTLoadError(f"gt.txt not found: {gt_path}")
    try:
        gt_text = gt_path.read_text(encoding=encoding)
    except UnicodeDecodeError as exc:
        raise MOTLoadError(
            f"{gt_path}: cannot decode as {encoding}: {exc}"
        ) from exc

    annotations = parse_mot_text(gt_text, source_name=str(gt_path))

    class_mapping: Dict[int, str] = {}
    labels_loaded = False
    if labels_path is not None:
        labels_path = Path(labels_path)
        if not labels_path.is_file():
            raise MOTLoadError(f"labels.txt not found: {labels_path}")
        try:
            labels_text = labels_path.read_text(encoding=encoding)
        except UnicodeDecodeError as exc:
            raise MOTLoadError(
                f"{labels_path}: cannot decode as {encoding}: {exc}"
            ) from exc
        class_mapping = parse_labels_text(
            labels_text, source_name=str(labels_path)
        )
        labels_loaded = True

    seq = _build_sequence(
        annotations=annotations,
        class_mapping=class_mapping,
        source_path=str(gt_path),
        frame_count=frame_count,
    )
    seq.metadata["labels_loaded"] = labels_loaded
    seq.metadata["labels_path"] = (
        str(labels_path) if labels_path is not None else None
    )
    return seq


# --------------------------------------------------------------------------- #
# Internal assembly
# --------------------------------------------------------------------------- #

def _build_sequence(
    annotations: List[MOTAnnotation],
    class_mapping: Dict[int, str],
    source_path: Optional[str],
    frame_count: Optional[int],
) -> MOTSequence:
    """Assemble a ``MOTSequence`` from a flat list of annotations."""
    if frame_count is not None:
        if frame_count < 0:
            raise MOTLoadError(
                f"frame_count must be non-negative, got {frame_count}"
            )
        if annotations:
            max_ann_frame = max(a.frame for a in annotations)
            if frame_count < max_ann_frame:
                raise MOTFormatError(
                    f"frame_count={frame_count} is smaller than the "
                    f"largest annotated frame ({max_ann_frame}); the "
                    f"annotation data is inconsistent with the supplied "
                    f"frame count"
                )

    annotations_sorted = sorted(
        annotations, key=lambda a: (a.frame, a.track_id)
    )
    by_frame: Dict[int, List[MOTAnnotation]] = {}
    by_track: Dict[int, List[MOTAnnotation]] = {}
    for ann in annotations_sorted:
        by_frame.setdefault(ann.frame, []).append(ann)
        by_track.setdefault(ann.track_id, []).append(ann)

    return MOTSequence(
        annotations=annotations_sorted,
        annotations_by_frame=by_frame,
        annotations_by_track=by_track,
        frames=sorted(by_frame.keys()),
        track_ids=sorted(by_track.keys()),
        class_mapping=dict(class_mapping),
        num_annotations=len(annotations_sorted),
        frame_count=frame_count,
        source_path=source_path,
    )