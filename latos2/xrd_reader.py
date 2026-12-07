"""Bruker XRD scans saved as RAW4 text exports.

The layout, from real exports::

    ;RAW4.00
    [RawHeader]
    Date=06/17/2026
    Time=12:29:23
    [VarInfo]
    Type=SAMPLEID
    Value=...
    [HardwareConfiguration]
    Anode=Cu
    Alpha1=1.5406
    Alpha2=1.54439
    GoniometerDiameter=560
    [RangeHeader]
    ActuallyUsedLambda=1.5418
    Start=3
    Increment=0.0204724
    Steps=587
    ...
    [Data]
         Angle,       PSD,
             3,      2875,

What it keeps, and what it refuses to do
----------------------------------------
* **Header keys are read per section.** The same key can mean different things
  in different sections (``Time`` is a clock time in ``[RawHeader]`` and a
  counting time in ``[RangeHeader]``), so a key is never looked up across
  sections. Within a section the first value is kept.
* **The wavelength is the one the instrument reports it used**
  (``ActuallyUsedLambda``), in ångström. Nothing is assumed when it is missing.
* **Date and time are kept verbatim.** The export does not say whether its dates
  are month/day or day/month.
* **The file is opened read-only and is never written to.** Its SHA-256 is
  taken from its bytes.
* **A layout that does not match is refused, not repaired**: several ranges, a
  missing wavelength, a data row that is not two numbers, a point count that
  disagrees with the header, or angles that do not increase.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = ["XrdFormatError", "XrdScan", "read_raw4_txt"]

_MAGIC = ";RAW4"
_SECTION = re.compile(r"^\[([^\]]+)\]$")
_KEY = re.compile(r"^([^=]+)=(.*)$")


class XrdFormatError(ValueError):
    """The file is not a Bruker RAW4 text export this reader accepts."""


@dataclass(frozen=True, slots=True)
class XrdScan:
    """One single-range XRD scan.

    Attributes:
        source: The file that was read.
        sha256: SHA-256 of its bytes.
        size_bytes: Its size.
        sections: Header values by section, verbatim; the first value of a
            repeated key is kept.
        var_info: The ``[VarInfo]`` Type → Value pairs, such as ``SAMPLEID``.
        date: ``[RawHeader] Date``, verbatim.
        time: ``[RawHeader] Time``, verbatim.
        anode: The X-ray tube anode, such as ``Cu``.
        wavelength_a: The wavelength used, in Å.
        alpha1_a: Kα1 wavelength in Å, if given.
        alpha2_a: Kα2 wavelength in Å, if given.
        goniometer_radius_mm: Half the goniometer diameter, if given.
        columns: The data block's column captions, such as ``("Angle", "PSD")``.
        two_theta: 2θ in degrees, increasing. Read-only.
        counts: Intensity as exported (counts per step). Read-only.
    """

    source: Path
    sha256: str
    size_bytes: int
    sections: dict[str, dict[str, str]]
    var_info: dict[str, str]
    date: str
    time: str
    anode: str | None
    wavelength_a: float
    alpha1_a: float | None
    alpha2_a: float | None
    goniometer_radius_mm: float | None
    columns: tuple[str, ...]
    two_theta: np.ndarray
    counts: np.ndarray

    @property
    def start_deg(self) -> float:
        return float(self.two_theta[0])

    @property
    def end_deg(self) -> float:
        return float(self.two_theta[-1])

    @property
    def step_deg(self) -> float:
        return float(np.median(np.diff(self.two_theta)))

    @property
    def timestamp(self) -> str:
        """Date and time as the export wrote them."""
        return f"{self.date} {self.time}".strip()

    @property
    def max_d_a(self) -> float:
        """The largest d-spacing the scan reaches: Bragg's law at its first angle.

        A reflection at larger d was never in range, so its absence says nothing.
        """
        return self.wavelength_a / (2.0 * math.sin(math.radians(self.start_deg / 2.0)))

    def header(self, section: str, key: str) -> str | None:
        return self.sections.get(section, {}).get(key)


def _number(scan_name: str, section: str, key: str, text: str | None, required: bool = False) -> float | None:
    if text is None:
        if required:
            raise XrdFormatError(f"{scan_name}: [{section}] has no {key}")
        return None
    try:
        return float(text)
    except ValueError:
        raise XrdFormatError(f"{scan_name}: [{section}] {key}={text!r} is not a number") from None


def read_raw4_txt(path: str | Path) -> XrdScan:
    """Read one Bruker RAW4 text export.

    Raises:
        XrdFormatError: If the file is not a single-range RAW4 text export
            laid out as described in the module documentation.
        OSError: If it cannot be read.
    """
    path = Path(path)
    raw = path.read_bytes()
    name = path.name
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", errors="replace")
    lines = text.splitlines()
    if not lines or not lines[0].strip().upper().startswith(_MAGIC):
        raise XrdFormatError(f"{name}: not a Bruker RAW4 text export (the first line is not ';RAW4…')")

    sections: dict[str, dict[str, str]] = {}
    var_info: dict[str, str] = {}
    data: list[tuple[int, str]] = []
    current, pending_type = "", None
    for number, line in enumerate(lines, start=1):
        stripped = line.strip()
        match = _SECTION.match(stripped)
        if match:
            current, pending_type = match.group(1).strip(), None
            continue
        if current == "Data":
            if stripped:
                data.append((number, stripped))
            continue
        key_value = _KEY.match(stripped)
        if not key_value:
            continue
        key, value = key_value.group(1).strip(), key_value.group(2).strip()
        if current == "VarInfo":
            if key == "Type":
                pending_type = value
            elif key == "Value" and pending_type:
                var_info.setdefault(pending_type, value)
                pending_type = None
            continue
        sections.setdefault(current, {}).setdefault(key, value)

    raw_header = sections.get("RawHeader", {})
    ranges = raw_header.get("NumberOfRanges", "1")
    if ranges.strip() != "1":
        raise XrdFormatError(f"{name}: the export holds {ranges} ranges; only single-range scans are read")
    hardware = sections.get("HardwareConfiguration", {})
    unit = hardware.get("WaveUnit", "A")
    if unit.strip() not in ("A", "Å"):
        raise XrdFormatError(f"{name}: wavelengths are in {unit!r}; only ångström (A) is read")
    wavelength = _number(name, "RangeHeader", "ActuallyUsedLambda",
                         sections.get("RangeHeader", {}).get("ActuallyUsedLambda"), required=True)
    if not wavelength > 0:
        raise XrdFormatError(f"{name}: the wavelength {wavelength} is not positive")
    steps = _number(name, "RangeHeader", "Steps", sections.get("RangeHeader", {}).get("Steps"), required=True)

    if not data:
        raise XrdFormatError(f"{name}: the [Data] block is empty")
    caption_line, caption = data[0]
    columns = tuple(part.strip() for part in caption.split(",") if part.strip())
    if len(columns) != 2 or any(_is_number(c) for c in columns):
        raise XrdFormatError(f"{name}: line {caption_line} should name two columns, such as 'Angle, PSD,'")
    angles, counts = [], []
    for number, row in data[1:]:
        fields = [part.strip() for part in row.split(",") if part.strip()]
        if len(fields) != 2 or not all(_is_number(f) for f in fields):
            raise XrdFormatError(f"{name}: line {number} is not an angle and an intensity: {row!r}")
        angles.append(float(fields[0]))
        counts.append(float(fields[1]))
    if len(angles) != int(steps):
        raise XrdFormatError(
            f"{name}: the header declares {int(steps)} steps but the data block has {len(angles)} rows"
        )
    two_theta = np.asarray(angles, dtype=float)
    intensity = np.asarray(counts, dtype=float)
    if len(two_theta) < 2 or not np.all(np.diff(two_theta) > 0):
        raise XrdFormatError(f"{name}: 2θ does not increase from row to row")
    if np.any(intensity < 0) or not np.all(np.isfinite(intensity)):
        raise XrdFormatError(f"{name}: the intensity column holds negative or non-finite values")
    if not 0.0 < two_theta[0] < two_theta[-1] < 180.0:
        raise XrdFormatError(f"{name}: 2θ runs from {two_theta[0]} to {two_theta[-1]}°, outside (0, 180)")
    two_theta.setflags(write=False)
    intensity.setflags(write=False)

    diameter = _number(name, "HardwareConfiguration", "GoniometerDiameter", hardware.get("GoniometerDiameter"))
    return XrdScan(
        source=path,
        sha256=hashlib.sha256(raw).hexdigest(),
        size_bytes=len(raw),
        sections=sections,
        var_info=var_info,
        date=raw_header.get("Date", ""),
        time=raw_header.get("Time", ""),
        anode=hardware.get("Anode"),
        wavelength_a=wavelength,
        alpha1_a=_number(name, "HardwareConfiguration", "Alpha1", hardware.get("Alpha1")),
        alpha2_a=_number(name, "HardwareConfiguration", "Alpha2", hardware.get("Alpha2")),
        goniometer_radius_mm=diameter / 2.0 if diameter and 0 < diameter < 9999 else None,
        columns=columns,
        two_theta=two_theta,
        counts=intensity,
    )


def _is_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True
