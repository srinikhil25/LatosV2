"""Milestone 5.1 acceptance tests: Bruker RAW4 reader, peak fit, d and c, experiment link, XRD workspace.

Every scan here is synthetic: written by the tests in the RAW4 text layout from
pseudo-Voigt peaks of known position on a known background, with Poisson noise
and a fixed seed, so each result can be checked against the value put in.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from latos2 import experiment as ex  # noqa: E402
from latos2.hioki_reader import file_sha256  # noqa: E402
from latos2.project_io import load_experiment, save_experiment  # noqa: E402
from latos2.xrd import FitError, bragg_d, fit_peak, pseudo_voigt  # noqa: E402
from latos2.xrd_export import XrdExportError, export_xrd  # noqa: E402
from latos2.xrd_reader import XrdFormatError, read_raw4_txt  # noqa: E402

LAMBDA = 1.5418
C_LAYERED = 18.50  # Å: c of the synthetic layered phase, so (002) and (004) sit at d = c/2 and c/4.


def _two_theta(d: float) -> float:
    return 2.0 * math.degrees(math.asin(LAMBDA / (2.0 * d)))


C002, C004 = _two_theta(C_LAYERED / 2), _two_theta(C_LAYERED / 4)


def _write_raw4(path: Path, two_theta, counts, steps: int | None = None, ranges: int = 1, lam: str | None = "1.5418",
                rows: list[str] | None = None) -> Path:
    lines = [";RAW4.00", "[RawHeader]", "Date=11/19/2026", f"NumberOfRanges={ranges}", "Time=10:00:00", "",
             "[HardwareConfiguration]", "Alpha1=1.5406", "Alpha2=1.54439", "Anode=Cu", "GoniometerDiameter=560",
             "WaveUnit=A", "", "[RangeHeader]"]
    if lam is not None:
        lines.append(f"ActuallyUsedLambda={lam}")
    lines += [f"Steps={len(two_theta) if steps is None else steps}", "Time=192", "", "[Data]", "     Angle,       PSD,"]
    lines += rows if rows is not None else [f"{t:g}, {c:g}," for t, c in zip(two_theta, counts, strict=True)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _scan_file(path: Path, peaks, start=3.0, end=40.0, background=200.0, tail=0.0, seed=3) -> Path:
    """Peaks as (area, 2θ centre, FWHM, η) on a flat background plus an optional low-angle tail."""
    x = np.round(np.arange(start, end + 1e-9, 0.02), 4)
    y = background + tail * np.exp(-(x - start) / 0.6)
    for area, center, fwhm, eta in peaks:
        y = y + pseudo_voigt(x, area, center, fwhm, eta, 0.0, 0.0, 0.0)
    return _write_raw4(path, x, np.random.default_rng(seed).poisson(y).astype(float))


def _layered(path: Path, seed=3) -> Path:
    return _scan_file(path, [(400.0, C002, 0.12, 0.5), (150.0, C004, 0.13, 0.5)], seed=seed)


def test_reader_and_refusals(tmp_path):
    path = _layered(tmp_path / "layered.txt")
    scan = read_raw4_txt(path)
    assert scan.two_theta.size == int(scan.header("RangeHeader", "Steps")) == 1851
    assert (scan.start_deg, scan.end_deg, scan.step_deg) == pytest.approx((3.0, 40.0, 0.02))
    assert scan.wavelength_a == LAMBDA and scan.anode == "Cu" and scan.goniometer_radius_mm == 280.0
    assert scan.alpha1_a == 1.5406 and scan.alpha2_a == 1.54439 and scan.columns == ("Angle", "PSD")
    assert scan.header("RawHeader", "Time") == "10:00:00" and scan.header("RangeHeader", "Time") == "192"
    assert scan.timestamp == "11/19/2026 10:00:00" and scan.sha256 == file_sha256(path)
    assert scan.max_d_a == pytest.approx(bragg_d(3.0, LAMBDA))
    assert not scan.counts.flags.writeable and not scan.two_theta.flags.writeable

    other = tmp_path / "xps.txt"
    other.write_text("Dataset wide:7(fabric)\nKinetic Energy(eV)\tBinding Energy(eV)\tIntensity(cps)\n", encoding="utf-8")
    with pytest.raises(XrdFormatError, match="not a Bruker RAW4"):
        read_raw4_txt(other)
    x, y = np.arange(3.0, 4.0, 0.02), np.full(50, 100.0)
    with pytest.raises(XrdFormatError, match="declares 60 steps"):
        read_raw4_txt(_write_raw4(tmp_path / "a.txt", x, y, steps=60))
    with pytest.raises(XrdFormatError, match="2 ranges"):
        read_raw4_txt(_write_raw4(tmp_path / "b.txt", x, y, ranges=2))
    with pytest.raises(XrdFormatError, match="ActuallyUsedLambda"):
        read_raw4_txt(_write_raw4(tmp_path / "c.txt", x, y, lam=None))
    with pytest.raises(XrdFormatError, match="line 22 is not an angle"):
        read_raw4_txt(_write_raw4(tmp_path / "d.txt", x[:2], y[:2], rows=["3, 100,", "3.02, n/a,"]))
    with pytest.raises(XrdFormatError, match="does not increase"):
        read_raw4_txt(_write_raw4(tmp_path / "e.txt", x[:2], y[:2], rows=["3.02, 100,", "3, 100,"]))
    with pytest.raises(XrdFormatError, match="negative"):
        read_raw4_txt(_write_raw4(tmp_path / "f.txt", x[:2], y[:2], rows=["3, 100,", "3.02, -1,"]))


def test_fit_recovers_a_known_peak(tmp_path):
    scan = read_raw4_txt(_scan_file(tmp_path / "one.txt", [(600.0, 6.0, 0.4, 0.5)], end=15.0, background=300.0,
                                    seed=1))
    fit = fit_peak(scan, 4.5, 7.5, (0, 0, 2))
    assert abs(fit.center - 6.0) < 0.01 and abs(fit.center - 6.0) < 4.0 * fit.center_se
    assert fit.fwhm == pytest.approx(0.4, rel=0.05) and 0.5 < fit.reduced_chi2 < 2.0
    assert fit.d == pytest.approx(LAMBDA / (2.0 * np.sin(np.radians(fit.center / 2.0))), rel=1e-12)
    assert fit.c == pytest.approx(2.0 * fit.d) and fit.c_se == pytest.approx(2.0 * fit.d_se)
    assert fit.d_se == pytest.approx(fit.d / np.tan(np.radians(fit.center / 2)) * np.radians(fit.center_se) / 2)
    assert not fit.warnings and fit.apex == pytest.approx(6.0, abs=0.03)
    # 0.1 mm sample displacement at R = 280 mm: Δ2θ = 2 s cos θ / R.
    assert fit.displacement_2theta == pytest.approx(np.degrees(2 * 0.1 * np.cos(np.radians(3.0)) / 280.0), rel=1e-3)
    assert fit.displacement_d > 10 * fit.d_se  # the systematic dwarfs the fit SE, and is reported beside it
    record = fit.record()
    assert record["result"]["d_A"] == fit.d and record["source"]["sha256_at_read"] == scan.sha256
    assert record["declarations"]["reflection"] == [0, 0, 2]

    assert fit_peak(scan, 4.5, 7.5, (1, 0, 3)).c is None  # c only for (0 0 l)
    edge = fit_peak(scan, 5.95, 8.0, (0, 0, 2))
    assert any("edge of the window" in w for w in edge.warnings)
    with pytest.raises(FitError, match="not inside the scanned range"):
        fit_peak(scan, 2.0, 7.5, (0, 0, 2))
    with pytest.raises(FitError, match="at least 15"):
        fit_peak(scan, 5.9, 6.1, (0, 0, 2))
    with pytest.raises(FitError, match="not all zero"):
        fit_peak(scan, 4.5, 7.5, (0, 0, 0))


def test_two_orders_give_one_lattice_parameter(tmp_path):
    scan = read_raw4_txt(_layered(tmp_path / "layered.txt"))
    first = fit_peak(scan, C002 - 0.7, C002 + 0.7, (0, 0, 2))
    second = fit_peak(scan, C004 - 0.7, C004 + 0.7, (0, 0, 4))
    assert first.c == pytest.approx(C_LAYERED, abs=0.005) and second.c == pytest.approx(C_LAYERED, abs=0.005)
    assert abs(first.c - second.c) < 3.0 * math.hypot(first.c_se, second.c_se)
    assert not first.warnings
    # At 19° the Kα1–Kα2 split is a third of this FWHM; Kα2 is not stripped, and the fit says so.
    assert first.ka2_separation < second.ka2_separation
    assert [w for w in second.warnings if not w.startswith("Kα1 and Kα2")] == []
    assert len(second.warnings) == 1


def test_warnings_flag_fits_that_need_judgement(tmp_path):
    # A shoulder on the low-angle side: one symmetric profile puts the centre below the apex.
    shoulder = read_raw4_txt(_scan_file(tmp_path / "s.txt", [(400.0, C002, 0.12, 0.5), (160.0, C002 - 0.09, 0.12, 0.5)]))
    fit = fit_peak(shoulder, C002 - 0.7, C002 + 0.7, (0, 0, 2))
    assert fit.apex - fit.center > 0.01 and any("asymmetric" in w for w in fit.warnings)

    weak = read_raw4_txt(_scan_file(tmp_path / "w.txt", [(6.0, C002, 0.12, 0.5)]))
    assert any("weak" in w for w in fit_peak(weak, C002 - 0.7, C002 + 0.7, (0, 0, 2)).warnings)

    clean = read_raw4_txt(_scan_file(tmp_path / "c.txt", [(400.0, C002, 0.12, 0.5)]))
    assert any("FWHM; with less than about 3" in w for w in fit_peak(clean, C002 - 0.15, C002 + 0.15, (0, 0, 2)).warnings)

    # The window is the researcher's: past a steep low-angle tail the tallest point is another peak.
    tail = read_raw4_txt(_scan_file(tmp_path / "t.txt", [(150.0, 5.6, 0.45, 0.3), (300.0, 14.6, 0.2, 0.5)],
                                    tail=3000.0))
    beyond = tail.two_theta > 4.0
    assert tail.two_theta[beyond][np.argmax(tail.counts[beyond])] == pytest.approx(14.6, abs=0.03)
    low = fit_peak(tail, 4.5, 7.5, (0, 0, 2))
    assert low.center == pytest.approx(5.6, abs=0.03) and not low.warnings
    assert any("beginning of the scan" in w for w in fit_peak(tail, 3.0, 7.5, (0, 0, 2)).warnings)


def test_xrd_sessions_in_an_experiment(tmp_path):
    exp = ex.Experiment(
        name="Layered films",
        inputs=[ex.InputVariable("Anneal temperature", "discrete", "°C", levels=["100", "200"])],
        outputs=[ex.OutputDefinition("d(002)", ex.XRD_UNIT, "xrd:d"), ex.OutputDefinition("c", ex.XRD_UNIT, "xrd:c")],
    )
    s1 = ex.Specimen("S1", inputs={"Anneal temperature": 100.0})
    s2 = ex.Specimen("S2", inputs={"Anneal temperature": 200.0})
    exp.specimens += [s1, s2]
    path = _layered(tmp_path / "scans" / "s1.txt")
    record = fit_peak(read_raw4_txt(path), C002 - 0.7, C002 + 0.7, (0, 0, 2)).record()
    ex.attach(exp, s1, ex.xrd_measurement(record, exp.output("d(002)"), "", "primary"))
    ex.attach(exp, s1, ex.xrd_measurement(record, exp.output("c"), "", "primary"))  # same scan, another output
    with pytest.raises(ValueError, match="already attached to S1 for d"):
        ex.attach(exp, s1, ex.xrd_measurement(record, exp.output("d(002)"), "", "supplementary"))
    with pytest.raises(ValueError, match="belongs to one specimen"):
        ex.attach(exp, s2, ex.xrd_measurement(record, exp.output("d(002)"), "", "primary"))
    d = ex.primary_measurement(exp, s1, "d(002)")
    assert d.value == pytest.approx(C_LAYERED / 2, abs=0.003) and d.unit == "Å" and d.label == "XRD (002)"
    assert d.sem == record["result"]["d_se_A"] and d.n is None
    assert ex.primary_measurement(exp, s1, "c").value == pytest.approx(2 * d.value)
    assert not [m for m in ex.specimen_messages(exp, s1) if m.level == "warning"]
    non_basal = fit_peak(read_raw4_txt(path), C002 - 0.7, C002 + 0.7, (1, 0, 1)).record()
    with pytest.raises(ValueError, match="needs a .0 0 l. reflection"):
        ex.xrd_measurement(non_basal, exp.output("c"), "", "primary")
    with pytest.raises(ValueError, match="cannot be attached"):
        ex.xrd_measurement(record, ex.OutputDefinition("S", "mV/K", "hioki:combined"), "", "primary")

    reopened = load_experiment(save_experiment(exp, tmp_path / "films"))
    again = ex.primary_measurement(reopened, reopened.specimen("S1"), "d(002)")
    assert again == d and again.source_sha256 == file_sha256(path)
    assert set(ex.check_sources(reopened).values()) == {"ok"}
    with path.open("a", encoding="utf-8") as handle:
        handle.write("\n")
    assert set(ex.check_sources(reopened).values()) == {"changed"}


@pytest.mark.skip(reason="XRD Analyzer is hidden and blocked in MainWindow (D1 alternative, 2026-12-30)")
def test_xrd_workspace_gui(tmp_path):
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication

    from latos2.ui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    settings = QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat)
    window.settings = window.experiment_view.settings = window.xrd_view.settings = settings
    window.set_mode("xrd")
    view = window.xrd_view
    assert window.windowTitle() == "Latos V2 — XRD Analyzer" and not view.fit_button.isEnabled()
    path = _layered(tmp_path / "scans" / "layered.txt")
    assert view.open_scan(path) and view.fit_button.isEnabled()
    view.set_window(C002 - 0.7, C002 + 0.7)
    view.set_reflection(0, 0, 2)
    fit = view.fit()
    assert fit is not None and view.fits_table.rowCount() == 1 and view.current_fit() is fit
    assert fit.c == pytest.approx(C_LAYERED, abs=0.005)
    assert view.pattern_plot.figure.axes and view.fit_plot.figure.axes
    view.set_window(2.0, 7.5)
    assert view.fit() is None and "not inside the scanned range" in view.message.text()

    written = view.export(tmp_path / "out")
    names = {p.name for p in written}
    assert {"layered_xrd_fits.csv", "layered_xrd.json", "layered_pattern.png", "layered_fit_002.svg"} <= names
    with pytest.raises(XrdExportError, match="inside the folder holding the original scan"):
        export_xrd(view.scan, view.fits, path.parent / "export")

    window.set_mode("experiment")
    ev = window.experiment_view
    ev.add_output("d(002)", "", "xrd:d")
    assert ev.experiment.output("d(002)").unit == "Å"
    m = ev.attach_xrd(view.current_fit(), "S1", "d(002)", create=True)
    assert ev.experiment.specimen("S1").measurements == [m] and m.role == "primary"
    row = " ".join(ev.table.item(0, c).text() for c in range(ev.table.columnCount()))
    assert f"{m.value:.4f}" in row and "fit SE" in ev.table.horizontalHeaderItem(2).text()
    ev.dirty = False
    window.close()
    app.processEvents()


def test_xrd_hidden_and_blocked_in_ui(tmp_path):
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication, QComboBox, QPushButton

    from latos2.ui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    settings = QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat)
    window.settings = window.experiment_view.settings = window.xrd_view.settings = settings

    # D1 alternative: XRD mode action is hidden and set_mode("xrd") is blocked.
    assert not window.xrd_mode_action.isVisible()
    assert window.analyzer_mode_action.isVisible()
    assert window.experiment_mode_action.isVisible()
    assert window.optimization_mode_action.isVisible()
    with pytest.raises(ValueError, match="disabled in the UI"):
        window.set_mode("xrd")

    # D2 recommended: no visible Attach XRD button and no xrd: choices in Output Method dropdown.
    window.set_mode("experiment")
    ev = window.experiment_view
    ev.add_specimen("S1")
    ev.add_output("S_app", "mV/K", "hioki:combined")
    xrd_buttons = [b for b in ev.findChildren(QPushButton) if "XRD" in b.text()]
    assert not xrd_buttons
    method_combo = ev.outputs_table.cellWidget(0, 2)
    assert isinstance(method_combo, QComboBox)
    methods = [method_combo.itemData(i) for i in range(method_combo.count())]
    assert not any((m or "").startswith("xrd:") for m in methods)
    assert "hioki:combined" in methods and ex.MANUAL in methods

    ev.dirty = False
    window.close()
    app.processEvents()
