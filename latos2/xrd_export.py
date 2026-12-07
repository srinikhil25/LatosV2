"""Figures and export files for XRD peak fits.

An export writes, into a folder outside the one holding the original scan:
the fits table (CSV), the provenance record (JSON) and the figures (PNG at
300 dpi and SVG with editable text).
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from latos2.hioki_reader import file_sha256
from latos2.xrd import PeakFit
from latos2.xrd_reader import XrdScan

__all__ = ["XrdExportError", "draw_fit", "draw_pattern", "export_xrd"]

_DATA, _MODEL, _BACKGROUND, _WINDOW, _MARK = "#4d4d4d", "#c0392b", "#2471a3", "#f5b041", "#7d3c98"


class XrdExportError(RuntimeError):
    """The fits cannot be exported as asked."""


def draw_pattern(fig: Figure, scan: XrdScan, fits: list[PeakFit], window: tuple[float, float] | None = None,
                 log: bool = False):
    """The whole scan, the current window shaded and every fitted centre marked. Returns the axes."""
    fig.clear()
    ax = fig.add_subplot(111)
    counts = np.maximum(scan.counts, 0.5) if log else scan.counts
    ax.plot(scan.two_theta, counts, color=_DATA, lw=0.8)
    if log:
        ax.set_yscale("log")
    if window is not None:
        ax.axvspan(*window, color=_WINDOW, alpha=0.25, lw=0)
    for fit in fits:
        ax.axvline(fit.center, color=_MARK, lw=0.8, ls="--")
        ax.annotate(fit.label, (fit.center, 1.0), xycoords=("data", "axes fraction"), xytext=(2, -12),
                    textcoords="offset points", color=_MARK, fontsize=8)
    ax.set_xlabel("2θ (°)")
    ax.set_ylabel(f"Intensity ({scan.columns[1]}, counts per step)")
    ax.set_xlim(scan.start_deg, scan.end_deg)
    ax.set_title(f"{scan.source.name}  ·  λ = {scan.wavelength_a:g} Å ({scan.anode or '?'})", fontsize=9)
    return ax


def draw_fit(fig: Figure, fit: PeakFit) -> None:
    """The window's data with the fitted peak and background, and the residuals below."""
    fig.clear()
    top, bottom = fig.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    x, y = fit.window_data()
    fine = np.linspace(fit.window[0], fit.window[1], 601)
    top.plot(x, y, "o", ms=2.5, color=_DATA, label="Data")
    top.plot(fine, fit.model(fine), color=_MODEL, lw=1.2, label="Pseudo-Voigt + background")
    top.plot(fine, fit.background_line(fine), color=_BACKGROUND, lw=0.9, ls="--", label="Background")
    top.axvline(fit.center, color=_MODEL, lw=0.7, ls=":")
    if fit.apex is not None:
        top.axvline(fit.apex, color=_MARK, lw=0.7, ls=":", label="Apex")
    top.set_ylabel("Intensity (counts per step)")
    c_text = f", c = {fit.c:.3f} ± {fit.c_se:.3f} Å" if fit.c is not None else ""
    top.set_title(
        f"{fit.label}: 2θ = {fit.center:.4f} ± {fit.center_se:.4f}°, d = {fit.d:.4f} ± {fit.d_se:.4f} Å{c_text} "
        "(fit SE only)",
        fontsize=9,
    )
    top.legend(fontsize=7, frameon=False)
    bottom.plot(x, y - fit.model(x), "o", ms=2, color=_DATA)
    bottom.axhline(0.0, color=_MODEL, lw=0.7)
    bottom.set_xlabel("2θ (°)")
    bottom.set_ylabel("Residual")


def _inside(child: Path, parent: Path) -> bool:
    return child == parent or parent in child.parents


def _cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return "" if not math.isfinite(value) else f"{value:.8g}"
    return str(value)


def export_xrd(scan: XrdScan, fits: list[PeakFit], out_dir: Path) -> list[Path]:
    """Write the fits table, provenance record and figures to `out_dir`.

    Raises:
        XrdExportError: If there is no fit, `out_dir` is the scan's folder or
            inside it, or the scan changed since it was read.
    """
    if not fits:
        raise XrdExportError("fit at least one peak before exporting")
    source = scan.source.resolve()
    out_dir = Path(out_dir).resolve()
    if _inside(out_dir, source.parent):
        raise XrdExportError(
            f"{out_dir} is inside the folder holding the original scan; choose a folder outside it so the "
            "original measurement files stay untouched"
        )
    if file_sha256(source) != scan.sha256:
        raise XrdExportError(f"{source.name} changed since it was read; reopen it before exporting")
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = source.stem
    written = []

    records = [fit.record() for fit in fits]
    path = out_dir / f"{stem}_xrd_fits.csv"
    header = ["reflection", "window_lo_deg", "window_hi_deg", "center_2theta_deg", "center_se_deg", "fwhm_deg",
              "fwhm_se_deg", "eta", "height", "area", "reduced_chi2", "points", "d_A", "d_se_A", "c_A", "c_se_A",
              "apex_2theta_deg", "apex_se_deg", "ka2_separation_deg", "displacement_0.1mm_shift_2theta_deg",
              "displacement_0.1mm_shift_d_A", "warnings"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for fit, rec in zip(fits, records, strict=True):
            f, r, sy = rec["fit"], rec["result"], rec["systematics"]
            writer.writerow([_cell(v) for v in (
                fit.label, *fit.window, f["center_2theta_deg"], f["center_se_deg"], f["fwhm_deg"], f["fwhm_se_deg"],
                f["eta"], f["height"], f["area"], f["reduced_chi2"], f["points"], r["d_A"], r["d_se_A"], r["c_A"],
                r["c_se_A"], sy["apex_2theta_deg"], sy["apex_se_deg"], sy["ka2_separation_deg"],
                sy["displacement_shift_2theta_deg"], sy["displacement_shift_d_A"], " | ".join(rec["warnings"]),
            )])
    written.append(path)

    path = out_dir / f"{stem}_xrd.json"
    path.write_text(json.dumps({"fits": records}, indent=2, ensure_ascii=False), encoding="utf-8")
    written.append(path)

    with matplotlib.rc_context({"svg.fonttype": "none"}):
        drawings = [("pattern", lambda fig: draw_pattern(fig, scan, fits), (8.0, 4.5))]
        drawings += [
            (f"fit_{''.join(map(str, fit.hkl))}", lambda fig, fit=fit: draw_fit(fig, fit), (6.5, 5.0))
            for fit in fits
        ]
        for name, draw, size in drawings:
            fig = Figure(figsize=size, layout="constrained")
            FigureCanvasAgg(fig)
            draw(fig)
            for suffix in ("png", "svg"):
                target = out_dir / f"{stem}_{name}.{suffix}"
                fig.savefig(target, dpi=300, metadata={"Date": None} if suffix == "svg" else None)
                written.append(target)
    return written
