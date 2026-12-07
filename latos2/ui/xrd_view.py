"""The XRD Analyzer workspace: open a scan, fit declared reflections, export, attach."""

from __future__ import annotations

import html
from datetime import datetime
from pathlib import Path

from matplotlib.widgets import SpanSelector
from PySide6.QtCore import QSettings, QStandardPaths, Qt, Signal
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTabBar,
    QTableWidget,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from latos2.xrd import FitError, PeakFit, fit_peak
from latos2.xrd_export import XrdExportError, draw_fit, draw_pattern, export_xrd
from latos2.xrd_reader import XrdFormatError, XrdScan, read_raw4_txt
from latos2.ui import style
from latos2.ui.experiment_view import _item, _number, _plain, _section
from latos2.ui.panels import PlotPage, _fit_table_height, _label, _styled

_TABS = ("Pattern", "Peak Fit")


class XrdView(QWidget):
    """Fit one peak at a time in a window the researcher chooses, for a declared reflection."""

    statusMessage = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self.settings = QSettings("Latos", "LatosV2")
        self.scan: XrdScan | None = None
        self.fits: list[PeakFit] = []
        self._span: SpanSelector | None = None

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(self._build_explorer())
        splitter.addWidget(self._build_centre())
        splitter.addWidget(self._build_panel())
        splitter.setChildrenCollapsible(False)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([240, 780, 400])
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(splitter)
        self._refresh()

    # -- construction -------------------------------------------------------

    def _build_explorer(self) -> QWidget:
        panel = _styled(QWidget(), "panel")
        outer = QVBoxLayout(panel)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(_label("XRD Explorer", "panelTitle"))
        body = QWidget()
        layout = QVBoxLayout(body)
        layout.setContentsMargins(8, 8, 8, 8)
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.itemSelectionChanged.connect(self._on_tree)
        layout.addWidget(self.tree)
        outer.addWidget(body, 1)
        panel.setMinimumWidth(200)
        return panel

    def _build_centre(self) -> QWidget:
        centre = _styled(QWidget(), "workspace")
        self.tabs = QTabBar()
        self.tabs.setObjectName("documentTabs")
        self.tabs.setDrawBase(False)
        self.tabs.setExpanding(False)
        for title in _TABS:
            self.tabs.addTab(title)
        toolbar = _styled(QWidget(), "plotToolbar")
        bar = QHBoxLayout(toolbar)
        bar.setContentsMargins(6, 3, 6, 3)
        bar.setSpacing(2)

        def tool(text: str, tip: str, slot) -> QToolButton:
            button = QToolButton()
            button.setText(text)
            button.setToolTip(tip)
            button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            button.clicked.connect(lambda _checked=False: slot())
            bar.addWidget(button)
            return button

        tool("Open scan…", "Open a Bruker RAW4 text export (.txt)", lambda: self.open_scan())
        self.export_button = tool("Export…", "Export the fits table, provenance record and figures", lambda: self.export())
        bar.addStretch(1)
        self.log_check = QCheckBox("Log intensity")
        self.log_check.toggled.connect(lambda _checked: self._draw_pattern())
        bar.addWidget(self.log_check)
        self.save_button = tool("Save figure…", "Save the graph shown as PNG (300 dpi) or SVG", self._save_figure)

        self.stack = QStackedWidget()
        self.pattern_plot = PlotPage()
        self.fit_plot = PlotPage()
        self.stack.addWidget(self.pattern_plot)
        self.stack.addWidget(self.fit_plot)
        self.tabs.currentChanged.connect(self.stack.setCurrentIndex)
        self.caption = _label("", "muted", True)
        self.caption.setContentsMargins(8, 4, 8, 6)
        layout = QVBoxLayout(centre)
        layout.setContentsMargins(6, 6, 6, 0)
        layout.setSpacing(0)
        layout.addWidget(self.tabs)
        page = _styled(QWidget(), "page")
        inner = QVBoxLayout(page)
        inner.setContentsMargins(0, 0, 0, 0)
        inner.setSpacing(0)
        inner.addWidget(toolbar)
        inner.addWidget(self.stack, 1)
        inner.addWidget(self.caption)
        layout.addWidget(page, 1)
        centre.setMinimumWidth(480)
        return centre

    def _build_panel(self) -> QWidget:
        panel = _styled(QWidget(), "panel")
        outer = QVBoxLayout(panel)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(_label("Peak Fit", "panelTitle"))
        body = _styled(QWidget(), "panel")
        layout = QVBoxLayout(body)
        layout.setContentsMargins(10, 2, 10, 10)
        layout.setSpacing(4)

        _section(layout, "Window and Reflection")
        layout.addWidget(_label(
            "Drag across the pattern, or type the 2θ window, then declare the reflection. Latos fits one peak "
            "in the window; it does not identify reflections or phases.", "muted", True,
        ))
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.lower_edit, self.upper_edit = QLineEdit(), QLineEdit()
        window = QHBoxLayout()
        window.addWidget(self.lower_edit, 1)
        window.addWidget(_label("to", "muted"))
        window.addWidget(self.upper_edit, 1)
        window.addWidget(_label("° 2θ", "muted"))
        for edit in (self.lower_edit, self.upper_edit):
            edit.editingFinished.connect(self._draw_pattern)
        self.hkl_spins = []
        reflection = QHBoxLayout()
        for name, value in (("h", 0), ("k", 0), ("l", 2)):
            spin = QSpinBox()
            spin.setRange(0, 30)
            spin.setValue(value)
            spin.setPrefix(f"{name} ")
            reflection.addWidget(spin)
            self.hkl_spins.append(spin)
        form.addRow("Window", window)
        form.addRow("Reflection", reflection)
        layout.addLayout(form)
        self.fit_button = QPushButton("Fit peak")
        self.fit_button.setDefault(True)
        self.fit_button.clicked.connect(lambda: self.fit())
        layout.addWidget(self.fit_button)
        self.message = _label("", wrap=True)
        self.message.setStyleSheet(f"color: {style.ERROR};")
        self.message.hide()
        layout.addWidget(self.message)

        _section(layout, "Fits")
        self.fits_table = QTableWidget(0, 4)
        self.fits_table.setHorizontalHeaderLabels(["Reflection", "2θ ± SE (°)", "d ± SE (Å)", "c ± SE (Å)"])
        self.fits_table.verticalHeader().setVisible(False)
        self.fits_table.verticalHeader().setDefaultSectionSize(22)
        self.fits_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.fits_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.fits_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.fits_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.fits_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.fits_table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.fits_table.itemSelectionChanged.connect(self._on_fit_selected)
        layout.addWidget(self.fits_table)
        self.remove_button = QPushButton("Remove fit")
        self.remove_button.clicked.connect(self._remove_selected)
        layout.addWidget(self.remove_button, 0, Qt.AlignmentFlag.AlignLeft)

        _section(layout, "Selected Fit")
        self.result_label = _label("", wrap=True)
        self.result_label.setTextFormat(Qt.TextFormat.RichText)
        self.result_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.result_label)
        self.warnings_label = _label("", wrap=True)
        self.warnings_label.setTextFormat(Qt.TextFormat.RichText)
        layout.addWidget(self.warnings_label)
        layout.addWidget(_label(
            "Attach the selected fit to a specimen from Experiment ▸ specimen form ▸ Attach XRD fit….", "muted", True,
        ))
        layout.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidget(body)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        outer.addWidget(scroll, 1)
        panel.setMinimumWidth(340)
        return panel

    # -- public operations --------------------------------------------------

    def open_scan(self, path: Path | None = None) -> bool:
        """Read a scan and show it. True when it was read."""
        if path is None:
            start = self.settings.value("last_xrd_dir", "")
            chosen, _ = QFileDialog.getOpenFileName(self, "Open XRD scan", str(start), "Bruker RAW4 text (*.txt)")
            if not chosen:
                return False
            path = Path(chosen)
        try:
            scan = read_raw4_txt(path)
        except (XrdFormatError, OSError) as exc:
            QMessageBox.critical(self, "Cannot read the scan", str(exc))
            return False
        self.settings.setValue("last_xrd_dir", str(Path(path).parent))
        self.scan, self.fits = scan, []
        self.lower_edit.clear()
        self.upper_edit.clear()
        self._refresh()
        self.tabs.setCurrentIndex(0)
        self.statusMessage.emit(f"Opened {scan.source.name}")
        return True

    def set_window(self, lower: float, upper: float) -> None:
        self.lower_edit.setText(_plain(lower))
        self.upper_edit.setText(_plain(upper))
        self._draw_pattern()

    def set_reflection(self, h: int, k: int, l: int) -> None:  # noqa: E741 - Miller index
        for spin, value in zip(self.hkl_spins, (h, k, l), strict=True):
            spin.setValue(value)

    def fit(self) -> PeakFit | None:
        """Fit the peak in the window for the declared reflection; it replaces an earlier fit of that reflection."""
        self.message.hide()
        if self.scan is None:
            return None
        try:
            lower, upper = _number(self.lower_edit.text()), _number(self.upper_edit.text())
            if lower is None or upper is None:
                raise FitError("enter the lower and upper 2θ of the window")
            result = fit_peak(self.scan, lower, upper, tuple(spin.value() for spin in self.hkl_spins))
        except (FitError, ValueError) as exc:
            text = str(exc)
            self.message.setText(text[:1].upper() + text[1:] + ("" if text.endswith(".") else "."))
            self.message.show()
            return None
        self.fits = [f for f in self.fits if f.hkl != result.hkl] + [result]
        self.fits.sort(key=lambda f: f.center)
        self._refresh(select=result)
        self.tabs.setCurrentIndex(1)
        self.statusMessage.emit(f"Fitted {result.label}: d = {result.d:.4f} ± {result.d_se:.4f} Å (fit SE)")
        return result

    def current_fit(self) -> PeakFit | None:
        """The fit selected in the Fits table."""
        rows = self.fits_table.selectionModel().selectedRows()
        return self.fits[rows[0].row()] if rows and rows[0].row() < len(self.fits) else None

    def export(self, out_dir: Path | None = None) -> list[Path]:
        """Export into a new folder under `out_dir`."""
        if self.scan is None or not self.fits:
            return []
        if out_dir is None:
            default = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DocumentsLocation)
            chosen = QFileDialog.getExistingDirectory(self, "Export into folder", str(self.settings.value("last_export_dir", default)))
            if not chosen:
                return []
            out_dir = Path(chosen)
        target = Path(out_dir) / f"{self.scan.source.stem}_xrd_{datetime.now():%Y%m%d-%H%M%S}"
        try:
            written = export_xrd(self.scan, self.fits, target)
        except (XrdExportError, OSError) as exc:
            QMessageBox.warning(self, "Export refused", str(exc))
            return []
        self.settings.setValue("last_export_dir", str(out_dir))
        self.statusMessage.emit(f"Exported {len(written)} files to {target}")
        return written

    # -- display ------------------------------------------------------------

    def _window(self) -> tuple[float, float] | None:
        try:
            lower, upper = _number(self.lower_edit.text()), _number(self.upper_edit.text())
        except ValueError:
            return None
        return (lower, upper) if lower is not None and upper is not None and upper > lower else None

    def _refresh(self, select: PeakFit | None = None) -> None:
        scan = self.scan
        self.fit_button.setEnabled(scan is not None)
        self.export_button.setEnabled(bool(self.fits))
        self.save_button.setEnabled(scan is not None)
        self._fill_tree()
        table = self.fits_table
        table.blockSignals(True)
        table.setRowCount(len(self.fits))
        for row, f in enumerate(self.fits):
            cells = [
                _item(f.label + ("  ⚠" if f.warnings else ""), tip="\n".join(f.warnings)),
                _item(f"{f.center:.4f} ± {f.center_se:.4f}", numeric=True),
                _item(f"{f.d:.4f} ± {f.d_se:.4f}", numeric=True),
                _item("—" if f.c is None else f"{f.c:.3f} ± {f.c_se:.3f}", numeric=True),
            ]
            if f.warnings:
                cells[0].setForeground(QColor(style.CAUTION))
            for col, cell in enumerate(cells):
                table.setItem(row, col, cell)
        table.blockSignals(False)
        if select is not None and select in self.fits:
            table.selectRow(self.fits.index(select))
        elif self.fits and not table.selectionModel().selectedRows():
            table.selectRow(len(self.fits) - 1)
        _fit_table_height(table)
        self.remove_button.setEnabled(bool(self.fits))
        self._draw_pattern()
        self._show_selected()

    def _fill_tree(self) -> None:
        tree, scan = self.tree, self.scan
        tree.blockSignals(True)
        tree.clear()
        if scan is None:
            tree.addTopLevelItem(QTreeWidgetItem(["No scan open"]))
            tree.blockSignals(False)
            return
        root = QTreeWidgetItem([scan.source.name])
        bold = QFont(root.font(0))
        bold.setBold(True)
        root.setFont(0, bold)
        root.setToolTip(0, str(scan.source))
        tree.addTopLevelItem(root)
        info = QTreeWidgetItem(root, ["Scan"])
        for text in (
            f"Recorded: {scan.timestamp} (as written)",
            f"2θ {scan.start_deg:g}–{scan.end_deg:g}°, step {scan.step_deg:.4g}°, {scan.two_theta.size} points",
            f"λ = {scan.wavelength_a:g} Å, {scan.anode or '?'} anode",
            f"Largest d in range: {scan.max_d_a:.2f} Å",
            f"SHA-256 {scan.sha256[:16]}…",
        ):
            QTreeWidgetItem(info, [text])
        fits = QTreeWidgetItem(root, [f"Fits: {len(self.fits)}"])
        for index, f in enumerate(self.fits):
            item = QTreeWidgetItem(fits, [f"{f.label}  d = {f.d:.4f} Å"])
            item.setData(0, Qt.ItemDataRole.UserRole, index)
        items = [root]
        while items:
            item = items.pop()
            item.setToolTip(0, item.toolTip(0) or item.text(0))
            items += [item.child(i) for i in range(item.childCount())]
        tree.expandAll()
        tree.blockSignals(False)

    def _draw_pattern(self) -> None:
        plot = self.pattern_plot
        if self.scan is None:
            plot.placeholder("Open a Bruker RAW4 text export (Open scan…)")
            plot.refresh()
            self.caption.setText("")
            return
        ax = draw_pattern(plot.figure, self.scan, self.fits, self._window(), self.log_check.isChecked())
        self._span = SpanSelector(ax, self._on_span, "horizontal", useblit=False, interactive=False,
                                  props={"alpha": 0.2, "facecolor": "#f5b041"})
        plot.refresh()
        self.caption.setText(
            "Each fit: an area-normalised pseudo-Voigt on a straight background in the chosen window; d = λ / "
            "(2 sin θ) with the wavelength the instrument reports; c = l·d for a declared (0 0 l) reflection. "
            "Uncertainties are the fit's standard errors only: without an internal standard the absolute 2θ "
            "carries an unknown zero and sample-displacement offset. Kα2 is not stripped."
        )

    def _show_selected(self) -> None:
        fit = self.current_fit()
        if fit is None:
            self.fit_plot.placeholder("Fit a peak to see it here")
            self.fit_plot.refresh()
            self.result_label.setText("—")
            self.warnings_label.setText("")
            return
        draw_fit(self.fit_plot.figure, fit)
        self.fit_plot.refresh()
        rows = [
            f"<b>{fit.label}</b> in {fit.window[0]:g}–{fit.window[1]:g}° 2θ ({fit.n_points} points)",
            f"2θ = <b>{fit.center:.4f}</b> ± {fit.center_se:.4f}°; FWHM {fit.fwhm:.4f} ± {fit.fwhm_se:.4f}°; η {fit.eta:.2f}",
            f"d = <b>{fit.d:.4f}</b> ± {fit.d_se:.4f} Å",
        ]
        if fit.c is not None:
            rows.append(f"c = l·d = <b>{fit.c:.4f}</b> ± {fit.c_se:.4f} Å")
        if fit.apex is not None:
            rows.append(f"Apex at {fit.apex:.4f} ± {fit.apex_se:.4f}° (model-free, for comparison)")
        rows.append(f"Reduced χ² {fit.reduced_chi2:.2f}; height {fit.height:.4g} counts above background")
        if fit.displacement_d is not None:
            rows.append(
                f"A 0.1 mm sample displacement would shift 2θ by {fit.displacement_2theta:.3f}° and d by "
                f"{fit.displacement_d:.4f} Å."
            )
        if fit.ka2_separation is not None:
            rows.append(f"Kα1–Kα2 separation here: {fit.ka2_separation:.3f}° (not stripped).")
        self.result_label.setText("<br>".join(rows))
        self.warnings_label.setText("<br>".join(
            f"<span style='color:{style.CAUTION}'>⚠</span> {html.escape(w)}" for w in fit.warnings
        ))

    def _on_span(self, lower: float, upper: float) -> None:
        if upper - lower > 0:
            self.set_window(round(lower, 3), round(upper, 3))

    def _on_fit_selected(self) -> None:
        fit = self.current_fit()
        if fit is not None:
            self.lower_edit.setText(_plain(fit.window[0]))
            self.upper_edit.setText(_plain(fit.window[1]))
            self.set_reflection(*fit.hkl)
            self._draw_pattern()
        self._show_selected()

    def _on_tree(self) -> None:
        item = self.tree.currentItem()
        index = item.data(0, Qt.ItemDataRole.UserRole) if item else None
        if index is not None:
            self.fits_table.selectRow(index)
            self.tabs.setCurrentIndex(1)

    def _remove_selected(self) -> None:
        fit = self.current_fit()
        if fit is not None:
            self.fits.remove(fit)
            self._refresh()

    def _save_figure(self) -> None:
        if self.scan is None:
            return
        plot = self.stack.currentWidget()
        name = f"{self.scan.source.stem}_{'pattern' if plot is self.pattern_plot else 'fit'}.png"
        start = self.settings.value(
            "last_export_dir", QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DocumentsLocation)
        )
        chosen, chosen_filter = QFileDialog.getSaveFileName(
            self, "Save figure", str(Path(start) / name), "PNG image, 300 dpi (*.png);;SVG vector, editable text (*.svg)"
        )
        if not chosen:
            return
        path = Path(chosen)
        if path.suffix.lower() not in (".png", ".svg"):
            path = path.with_suffix(".svg" if "SVG" in chosen_filter else ".png")
        source = self.scan.source.resolve().parent
        if path.parent.resolve() == source or source in path.parent.resolve().parents:
            QMessageBox.warning(self, "Save refused", "Choose a folder outside the one holding the original scan.")
            return
        svg = path.suffix.lower() == ".svg"
        plot.figure.savefig(path, dpi=300, metadata={"Date": None} if svg else None)
        self.statusMessage.emit(f"Saved {path}")
