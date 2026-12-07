"""One diffraction peak, fitted in a window the researcher chooses, and its d-spacing.

The researcher chooses the 2θ window and declares the reflection (h k l);
Latos never assigns a reflection or a phase. In the window, one peak is fitted:

    I(2θ) = A · [η · L(2θ) + (1 − η) · G(2θ)] + b0 + b1 · (2θ − m)

with G and L an area-normalised Gaussian and Lorentzian of one shared FWHM
centred at 2θ0, and m the window midpoint (a pseudo-Voigt on a straight
background). The fit is weighted least squares with Poisson weights; standard
errors come from the covariance scaled by the reduced χ².

From the fitted centre, Bragg's law gives d = λ / (2 sin θ0), with λ the
wavelength the instrument reports it used. For a declared (0 0 l) reflection,
c = l · d. Kα2 is not stripped; the separation of Kα1 and Kα2 at the fitted
angle is reported so its size can be judged.

**The uncertainty is the fit's alone.** Without an internal standard, the
absolute 2θ carries an unknown zero offset and sample-displacement shift; the
shift a 0.1 mm displacement would cause is reported next to every result.
"""

from __future__ import annotations

import math
import platform
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
import scipy
from scipy.optimize import curve_fit

import latos2
from latos2.xrd_reader import XrdScan

__all__ = ["MIN_POINTS", "FitError", "PeakFit", "bragg_d", "fit_peak", "pseudo_voigt", "reflection_label"]

MIN_POINTS = 15  # fewest data points a window may hold
DISPLACEMENT_MM = 0.1  # the sample displacement whose effect is reported
_GAUSS = math.sqrt(4.0 * math.log(2.0) / math.pi)
_LN16 = 4.0 * math.log(2.0)


class FitError(ValueError):
    """The peak cannot be fitted as asked; the message says why."""


def reflection_label(hkl: tuple[int, int, int]) -> str:
    h, k, l = hkl
    if all(0 <= i <= 9 for i in hkl):
        return f"({h}{k}{l})"
    return f"({h} {k} {l})"


def bragg_d(two_theta_deg: float, wavelength_a: float) -> float:
    """d = λ / (2 sin θ), in the wavelength's unit."""
    return wavelength_a / (2.0 * math.sin(math.radians(two_theta_deg) / 2.0))


def pseudo_voigt(x, area, center, fwhm, eta, b0, b1, mid):
    dx = x - center
    gauss = _GAUSS / fwhm * np.exp(-_LN16 * dx * dx / (fwhm * fwhm))
    lorentz = (2.0 / (math.pi * fwhm)) / (1.0 + 4.0 * dx * dx / (fwhm * fwhm))
    return area * (eta * lorentz + (1.0 - eta) * gauss) + b0 + b1 * (x - mid)


@dataclass(frozen=True)
class PeakFit:
    """A fitted peak, what it implies, and how far it can be trusted."""

    scan: XrdScan
    window: tuple[float, float]
    hkl: tuple[int, int, int]
    center: float
    center_se: float
    fwhm: float
    fwhm_se: float
    eta: float
    area: float
    area_se: float
    height: float
    background: tuple[float, float]  # b0, b1 about the window midpoint
    reduced_chi2: float
    n_points: int
    d: float
    d_se: float
    c: float | None
    c_se: float | None
    apex: float | None  # 2θ of the background-corrected maximum, from a parabola over the peak top
    apex_se: float
    ka2_separation: float | None  # Δ2θ between Kα1 and Kα2 at this d, degrees
    displacement_2theta: float | None  # shift of 2θ for a 0.1 mm displacement, degrees
    displacement_d: float | None  # the resulting change of d, Å
    warnings: tuple[str, ...]

    @property
    def label(self) -> str:
        return reflection_label(self.hkl)

    @property
    def basal(self) -> bool:
        return self.hkl[0] == 0 and self.hkl[1] == 0 and self.hkl[2] > 0

    def window_data(self) -> tuple[np.ndarray, np.ndarray]:
        lo, hi = self.window
        inside = (self.scan.two_theta >= lo) & (self.scan.two_theta <= hi)
        return self.scan.two_theta[inside], self.scan.counts[inside]

    def model(self, x: np.ndarray, with_background: bool = True) -> np.ndarray:
        b0, b1 = self.background if with_background else (0.0, 0.0)
        return pseudo_voigt(x, self.area, self.center, self.fwhm, self.eta, b0, b1, sum(self.window) / 2.0)

    def background_line(self, x: np.ndarray) -> np.ndarray:
        b0, b1 = self.background
        return b0 + b1 * (x - sum(self.window) / 2.0)

    def record(self) -> dict:
        """Provenance and result: what was read, declared, fitted and derived."""
        s = self.scan
        return {
            "software": {"name": "latos2", "version": latos2.__version__, "python": platform.python_version(),
                         "numpy": np.__version__, "scipy": scipy.__version__},
            "analysed_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source": {
                "path": str(s.source.resolve()),
                "sha256_at_read": s.sha256,
                "size_bytes": s.size_bytes,
                "format": "Bruker RAW4 text export",
                "first_timestamp": s.timestamp,
                "sample_id": s.var_info.get("SAMPLEID"),
                "points": int(s.two_theta.size),
                "start_2theta_deg": s.start_deg,
                "end_2theta_deg": s.end_deg,
                "step_2theta_deg": s.step_deg,
                "scan_type": s.header("RangeHeader", "ScanType"),
                "anode": s.anode,
                "wavelength_used_A": s.wavelength_a,
                "alpha1_A": s.alpha1_a,
                "alpha2_A": s.alpha2_a,
                "goniometer_radius_mm": s.goniometer_radius_mm,
                "intensity_column": s.columns[1],
                "max_visible_d_A": s.max_d_a,
            },
            "definition": {
                "quantity": "d-spacing of the declared reflection, from one fitted peak",
                "bragg": "d = λ / (2 sin θ); λ = the wavelength the instrument reports it used (ActuallyUsedLambda)",
                "c": "c = l · d, for a declared (0 0 l) reflection only",
                "fit": "area-normalised pseudo-Voigt (one FWHM, mixing η) on a straight background; weighted "
                       "least squares, Poisson weights; standard errors scaled by the reduced χ²",
                "uncertainty": "fit standard errors only. No internal standard: the absolute 2θ carries an "
                               "unknown zero offset and sample-displacement shift",
                "ka2": "not stripped",
            },
            "declarations": {"reflection": list(self.hkl), "window_2theta_deg": list(self.window)},
            "fit": {
                "center_2theta_deg": self.center, "center_se_deg": self.center_se,
                "fwhm_deg": self.fwhm, "fwhm_se_deg": self.fwhm_se, "eta": self.eta,
                "area": self.area, "area_se": self.area_se, "height": self.height,
                "background_b0": self.background[0], "background_b1_per_deg": self.background[1],
                "reduced_chi2": self.reduced_chi2, "points": self.n_points,
            },
            "result": {"d_A": self.d, "d_se_A": self.d_se, "c_A": self.c, "c_se_A": self.c_se},
            "systematics": {
                "apex_2theta_deg": self.apex,
                "apex_se_deg": self.apex_se if self.apex is not None else None,
                "d_at_apex_A": bragg_d(self.apex, s.wavelength_a) if self.apex is not None else None,
                "ka2_separation_deg": self.ka2_separation,
                "displacement_mm": DISPLACEMENT_MM,
                "displacement_shift_2theta_deg": self.displacement_2theta,
                "displacement_shift_d_A": self.displacement_d,
            },
            "warnings": list(self.warnings),
        }


def _apex(x: np.ndarray, net: np.ndarray, center: float, fwhm: float, step: float) -> tuple[float | None, float]:
    """The top of the background-corrected peak and its standard error, from a parabola.

    The parabola is fitted to the points within 0.35 FWHM (at least two steps)
    of the maximum of the lightly smoothed data. None when they do not form a
    maximum there.
    """
    half = max(1, int(round(0.15 * fwhm / step)))
    smooth = np.convolve(net, np.ones(2 * half + 1) / (2 * half + 1), mode="same")
    top = float(x[int(np.argmax(smooth))])
    reach = max(2.0 * step, 0.35 * fwhm)
    near = np.abs(x - top) <= reach
    if near.sum() < 4:
        return None, math.inf
    (a2, a1, _a0), cov = np.polyfit(x[near] - top, net[near], 2, cov=True)
    if not a2 < 0:
        return None, math.inf
    vertex = -a1 / (2.0 * a2)
    if abs(vertex) > reach:
        return None, math.inf
    grad = np.array([a1 / (2.0 * a2 * a2), -1.0 / (2.0 * a2), 0.0])  # ∂vertex/∂(a2, a1, a0)
    se = float(np.sqrt(max(grad @ cov @ grad, 0.0)))
    return top + float(vertex), se


def fit_peak(scan: XrdScan, lower: float, upper: float, hkl: tuple[int, int, int]) -> PeakFit:
    """Fit one peak in [lower, upper] degrees 2θ and derive d (and c for 0 0 l).

    Raises:
        FitError: If the window is not inside the scan, holds too few points,
            the reflection is not declared, or the fit does not converge.
    """
    hkl = tuple(int(i) for i in hkl)
    if len(hkl) != 3 or not any(hkl) or any(i < 0 for i in hkl):
        raise FitError("declare the reflection as three non-negative indices h k l, not all zero")
    if not upper > lower:
        raise FitError("the window's upper 2θ must be larger than its lower 2θ")
    if lower < scan.start_deg - 1e-9 or upper > scan.end_deg + 1e-9:
        raise FitError(
            f"the window {lower:g}–{upper:g}° is not inside the scanned range "
            f"{scan.start_deg:g}–{scan.end_deg:g}°"
        )
    inside = (scan.two_theta >= lower) & (scan.two_theta <= upper)
    x, y = scan.two_theta[inside], scan.counts[inside]
    if x.size < MIN_POINTS:
        raise FitError(f"the window holds {x.size} points; at least {MIN_POINTS} are needed")
    step = scan.step_deg
    mid = (lower + upper) / 2.0
    edge = max(3, x.size // 10)
    xb = np.concatenate([x[:edge], x[-edge:]])
    yb = np.concatenate([y[:edge], y[-edge:]])
    b1_0, b0_0 = np.polyfit(xb - mid, yb, 1)
    net = y - (b0_0 + b1_0 * (x - mid))
    peak = int(np.argmax(net))
    height_0 = max(float(net[peak]), 1.0)
    above = net >= height_0 / 2.0
    fwhm_0 = float(np.clip(above.sum() * step, 2.0 * step, (upper - lower) / 2.0))
    p0 = [height_0 * fwhm_0 * 1.064, float(x[peak]), fwhm_0, 0.5, b0_0, b1_0]
    bounds = ([0.0, lower, step / 2.0, 0.0, -np.inf, -np.inf], [np.inf, upper, upper - lower, 1.0, np.inf, np.inf])
    sigma = np.sqrt(np.maximum(y, 1.0))

    def model(xx, area, center, fwhm, eta, b0, b1):
        return pseudo_voigt(xx, area, center, fwhm, eta, b0, b1, mid)

    try:
        params, cov = curve_fit(model, x, y, p0=p0, sigma=sigma, absolute_sigma=False, bounds=bounds,
                                max_nfev=20000)
    except (RuntimeError, ValueError) as exc:
        raise FitError(f"the fit did not converge in this window ({exc})") from None
    if not np.all(np.isfinite(cov)):
        raise FitError("the fit's uncertainties cannot be estimated in this window; widen it or move it")
    area, center, fwhm, eta, b0, b1 = (float(v) for v in params)
    se = np.sqrt(np.diag(cov))
    residual = y - model(x, *params)
    dof = max(x.size - len(params), 1)
    reduced = float(np.sum((residual / sigma) ** 2) / dof)
    height = area * (eta * 2.0 / (math.pi * fwhm) + (1.0 - eta) * _GAUSS / fwhm)

    lam = scan.wavelength_a
    theta = math.radians(center) / 2.0
    d = bragg_d(center, lam)
    d_se = d / math.tan(theta) * math.radians(float(se[1])) / 2.0
    basal = hkl[0] == 0 and hkl[1] == 0
    c = hkl[2] * d if basal else None
    c_se = hkl[2] * d_se if basal else None

    ka2 = None
    if scan.alpha1_a and scan.alpha2_a and scan.alpha2_a / (2.0 * d) < 1.0:
        ka2 = math.degrees(2.0 * (math.asin(scan.alpha2_a / (2.0 * d)) - math.asin(scan.alpha1_a / (2.0 * d))))
    shift_2theta = shift_d = None
    if scan.goniometer_radius_mm:
        shift_2theta = math.degrees(2.0 * DISPLACEMENT_MM * math.cos(theta) / scan.goniometer_radius_mm)
        shift_d = abs(bragg_d(center - shift_2theta, lam) - d)

    apex, apex_se = _apex(x, y - (b0 + b1 * (x - mid)), center, fwhm, step)

    warnings = []
    if apex is not None and abs(apex - center) > max(3.0 * math.hypot(float(se[1]), apex_se), step / 2.0):
        warnings.append(
            f"The peak is asymmetric: its apex is at {apex:.4f}°, {apex - center:+.4f}° from the fitted centre. "
            f"d at the apex would be {bragg_d(apex, lam):.4f} Å ({bragg_d(apex, lam) - d:+.4f} Å); the choice of "
            "position measure matters more than the fit's standard error."
        )
    if reduced > 10.0:
        warnings.append(
            f"The pseudo-Voigt does not describe this peak's shape closely (reduced χ² = {reduced:.0f}); the "
            "standard errors are scaled by it."
        )
    margin = max(fwhm, 3.0 * step)
    if center - lower < margin or upper - center < margin:
        warnings.append("The peak lies at the edge of the window; widen the window so it holds the whole peak.")
    if (upper - lower) < 3.0 * fwhm:
        warnings.append(
            f"The window spans {(upper - lower) / fwhm:.1f} FWHM; with less than about 3, the background is "
            "poorly separated from the peak."
        )
    noise = float(np.std(residual))
    if noise > 0 and height < 3.0 * noise:
        warnings.append(f"The peak is weak: its height is {height / noise:.1f} times the residual scatter.")
    if fwhm < 2.0 * step:
        warnings.append("The peak is narrower than two steps; its shape is under-resolved.")
    if ka2 is not None and ka2 > fwhm / 4.0:
        warnings.append(
            f"Kα1 and Kα2 are {ka2:.3f}° apart here, not small against the FWHM ({fwhm:.3f}°); Kα2 is not "
            f"stripped, so the position is the Kα1/Kα2 mixture's (λ = {lam:g} Å)."
        )
    if lower < scan.start_deg + 2.0 * step:
        warnings.append("The window starts at the beginning of the scan.")

    return PeakFit(
        scan=scan, window=(float(lower), float(upper)), hkl=hkl,
        center=center, center_se=float(se[1]), fwhm=fwhm, fwhm_se=float(se[2]), eta=eta,
        area=area, area_se=float(se[0]), height=height, background=(b0, b1),
        reduced_chi2=reduced, n_points=int(x.size), d=d, d_se=d_se, c=c, c_se=c_se, apex=apex, apex_se=apex_se,
        ka2_separation=ka2, displacement_2theta=shift_2theta, displacement_d=shift_d,
        warnings=tuple(warnings),
    )
