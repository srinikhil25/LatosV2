# Latos V2

**A scientific workbench for experimental materials informatics.**

Latos is a local desktop application, under development, that helps researchers
work with authentic laboratory measurements, organize experimental observations
and make traceable decisions about what to measure or synthesize next.

Its research goal is one usable workflow that connects:

- **Authentic laboratory measurement analysis.** Raw instrument files, with their
  units, settings and sample relationships preserved.
- **Researcher-defined experiments.** Inputs, outputs, constraints and objectives
  set by the researcher, not fixed by the software.
- **Bayesian optimization.** Established methods for choosing the next
  experiments.
- **Laboratory-ready recommendations.** Feasible, concrete instructions for the
  next experiment.
- **Prospective validation.** Predictions recorded before synthesis and checked
  against the measurements that follow.
- **Small-data scientific reliability.** An honest account of how models and
  uncertainty estimates behave in small, noisy experimental campaigns.

Latos is not specific to ionic liquids, thermoelectrics, one material system or any
fixed set of input variables.

**Current status:** Milestone 1 (HIOKI Measurement Analyzer) and Milestone 2
(experiment definition and observation management) are complete. Milestone 3
(Gaussian-process modeling and Bayesian optimization) is implemented and awaiting
researcher review; it produces provisional recommendations. Milestone 4 (frozen predictions, prospective scoring and the
preparation sheet) is implemented and awaiting researcher review; no prospective
test has been measured yet. Milestone 5.1 (XRD peak analysis) is implemented and
awaiting researcher review. Latos V2 is a research prototype, not a validated
general-purpose optimization product.

## Application

The research application is **ionic-liquid-soaked cotton:** time-resolved
thermovoltage analysis and composition optimization, followed by planned
prospective measurement. This is the first implementation and optimization
demonstration. It is an application dataset, not a permanent restriction on the
experiment-definition or optimization architecture. The XRD Analyzer is not tied
to a dataset; it reads any supported Bruker export.

## Available now

### HIOKI Measurement Analyzer (M1)

- Opens supported HIOKI Memory HiLogger Excel exports read-only, retaining the
  original channel labels and units.
- Uses Event marks to identify heating and cooling cycles.
- Plots temperature, temperature difference and voltage against time; voltage
  against temperature difference; and a comparison of coefficients across cycles.
- Computes whole-cycle, heating-only and cooling-only **apparent dynamic**
  coefficients, with cycle mean, SD and within-specimen SEM.
- Requires explicit channel assignments and voltage-lead polarity. Polarity is
  never inferred from file names.
- Lets the researcher exclude a cycle from the specimen value, such as an initial
  test cycle recorded in the lab notebook, with the reason recorded. Excluded
  cycles remain visible and are marked in every view and export.
- Exports per-cycle and summary CSV files, a provenance JSON record and PNG/SVG
  figures.

**Workflow:** Open workbook → Confirm channels and polarity → Inspect cycles and
graphs → Export results.

### Experiment workspace (M2)

- **Definition:** inputs (continuous, discrete or categorical, with units and
  allowed ranges or values), mixtures of any number of components with a fixed
  or variable total mass, and outputs with units and a goal (maximize, minimize
  or reach a target).
- **Observations:** one table row per physical specimen, with mass fractions,
  input values, each output's response, the raw masses and the source recording.
  Missing or out-of-range entries are flagged against the specimen.
- **Measurement sessions:** a HIOKI analysis is attached to a specimen as a
  session, copying the analyzer's values and provenance without recalculation.
  Several sessions of one specimen, such as forward and reversed leads, are kept
  side by side. One explicitly chosen **primary** session supplies the
  specimen's response, and sessions are never averaged together. Values
  measured elsewhere can be entered by hand.
- **Persistence:** an experiment saves to, and reopens from, a single
  `.latos.json` file.

Constraints are currently limited to input ranges, allowed levels and a fixed
total mass. Constraints that relate several inputs are not yet supported.

### Optimization workspace (M3)

- **Surrogate model:** a Gaussian process (Matérn 5/2, one length-scale per
  input, inputs scaled to the search range) fitted to one output of the
  experiment, one observation per independent specimen. Each specimen's
  within-specimen SEM is its observation noise, optionally with an additional
  noise level set by the researcher. The fit uses a recorded random seed.
- **Design space:** the experiment's continuous and discrete inputs and, for a
  mixture of N components, N − 1 mass fractions with the last as the balance. The
  researcher sets the search domain; specimens outside it, or without a usable
  response, are listed with the reason they are not in the fit.
- **Acquisition:** expected improvement for maximize or minimize goals, expected
  gain in closeness for a target value, or the largest model uncertainty for
  exploration. Candidates respect bounds, mixture constraints, allowed levels and a
  minimum separation from measured conditions, unless replicates are allowed.
- **Recommendation:** one provisional candidate with its predicted response,
  model standard deviation and an illustrative model-based 95 % interval, plus the
  weighed masses for a total mass the researcher enters, checked after rounding to
  the balance resolution. It is labelled *Provisional recommendation, awaiting
  researcher review* and is not frozen or scored.
- **Small-data evaluation:** leave-one-out predictions with hyperparameters
  refitted in every fold, the number inside the nominal 95 % interval, a
  comparison across additional-noise levels, and a space-filling baseline
  candidate for comparison of decisions.
- Surrogate and acquisition graphs are drawn for one optimization variable;
  with more, results are reported in tables. Categorical inputs and total mass as
  a design variable are not yet supported.

The optimization settings are saved in the experiment file. The fitted model is
not saved; refitting with the same data, settings and seed reproduces it.

### Frozen predictions and prospective tests (M4)

- **Freeze:** after a fit, **Freeze prediction…** fixes the recommendation as P1,
  P2, … before the specimen is prepared: the condition, the predicted mean and
  model SD, the SD and 95 % interval for a new measurement, the best response
  measured so far, the masses to weigh (when a total is entered) and the full
  model record. The experiment file is saved at once. The same recommendation
  cannot be frozen twice.
- **Never edited, never deleted:** a frozen prediction stores a SHA-256 digest of
  its content; one edited outside Latos is shown as *Altered outside Latos*. While
  no specimen tests it, it can be withdrawn with a reason; it stays in the
  experiment, shown as withdrawn. Inputs, outputs and components a frozen
  prediction refers to cannot be renamed.
- **Preparation sheet:** **Export preparation sheet…** writes a one-page PDF with
  the composition (fractions and wt %), the masses to weigh, the prediction, blank
  lines for the actual masses, dates and operator, and the steps back into Latos.
- **Link:** in the Experiment specimen form, **Tests prediction** records which
  prediction a new specimen was prepared to test. A specimen that was in the
  prediction's own fit cannot test it.
- **Score** (Optimization ▸ Predictions): the specimen's primary measurement
  against the frozen values only: error, z = error / frozen predictive SD,
  whether it lies inside the frozen 95 % interval, the gain over the best response
  measured before freezing, and how far the specimen's actual composition and
  inputs lie from the frozen condition (reported, not corrected for). The interval
  is not recomputed with the new specimen's SEM.
- **Prospective check:** the recording's first time stamp is compared with the
  time of freezing: *after the freeze*, *before the freeze*, or *not confirmed*.
  HIOKI dates such as 12/1/2026 can be read as month/day or day/month; when the
  two readings disagree, Latos does not choose. Values entered by hand have no
  recording time.
- A single test is reported as one test: it neither validates nor refutes the
  model. Linked specimens enter the next fit like any other observation.

### XRD Analyzer (M5.1)

- **Reads** Bruker RAW4 text exports (`;RAW4` header, one scan range) read-only,
  identified by SHA-256, with the wavelength the instrument reports
  (`ActuallyUsedLambda`) and the goniometer radius. Other formats, several ranges,
  a missing wavelength or a row count that disagrees with the header are refused.
- **Window and reflection are the researcher's:** drag across the pattern or type
  the 2θ window, and declare the reflection (h k l). Latos does not identify
  peaks, reflections or phases.
- **Fit:** one area-normalised pseudo-Voigt (shared FWHM, mixing η) on a straight
  background, least squares with Poisson weights. Reported: centre 2θ, FWHM, η,
  area and height, each with its standard error, and the reduced χ².
- **d and c:** d = λ / (2 sin θ); c = l · d for a declared (0 0 l) reflection.
  Uncertainties are the fit's standard errors only.
- **Systematics, reported beside the result, never folded in:** a model-free apex
  position for comparison with the fitted centre, the 2θ and d shift a 0.1 mm
  sample displacement would cause, and the Kα1–Kα2 separation (Kα2 is not
  stripped). Without an internal standard, absolute 2θ carries an unknown zero and
  displacement offset.
- **Warnings** for a centre at the window edge, a window narrower than 3 FWHM, a
  weak or under-resolved peak, a reduced χ² above 10, an asymmetric peak (apex and
  centre disagree), a resolvable Kα2 and a window at the scan start.
- **Link:** in Experiment, **Attach XRD fit…** attaches the selected fit to a
  specimen as a session for an output measured by *XRD d-spacing* or *XRD c = l·d*
  (in Å), with the scan's SHA-256 and the full fit record. One scan belongs to one
  specimen.
- **Export:** fits table (CSV), provenance record (JSON), and the pattern and each
  fit with residuals (PNG at 300 dpi and SVG).

Not included: phase identification, Rietveld refinement, crystallite size
(Scherrer), Kα2 stripping and instrument-zero calibration.

## Getting started

On Windows, from the Latos V2 project directory with the project's virtual
environment and dependencies installed:

```powershell
.venv\Scripts\python -m latos2
```

1. In **HIOKI Analyzer**, choose **File ▸ Open workbook…**, confirm the channel
   roles and voltage-lead polarity from the laboratory record, then inspect and
   export the results.
2. In **Experiment**, define the mixture, inputs and outputs on the Definition
   tab, add specimens, and use **Attach HIOKI analysis…** to attach the analysis
   shown in the analyzer to a specimen.
3. In **Optimization**, choose the output, goal and search domain, then use
   **Fit model and recommend**. Enter a total mass to obtain the masses to weigh.
4. To test the recommendation, use **Freeze prediction…** before preparing the
   specimen, and export its preparation sheet from **Predictions**. After
   measuring, add the specimen in **Experiment**, attach its recording and set
   **Tests prediction**; **Predictions** then shows the score.
5. In **XRD Analyzer**, use **Open scan…** on a Bruker RAW4 `.txt` export, drag
   across the peak, set the reflection and use **Fit peak**. In **Experiment**,
   add an output measured by *XRD d-spacing* and use **Attach XRD fit…** on the
   specimen.

For dependency details, see `pyproject.toml`. Latos is not yet packaged as a
standalone installer.

## Scientific conventions

| Quantity | Current implementation |
|---|---|
| Temperature difference | ΔT = T_hot − T_cold, in K |
| Recorded voltage | V_rec = V(+) − V(−), converted from the instrument's recorded unit to mV |
| Polarity | σ = +1 if V+ is on the cold electrode, −1 if V+ is on the hot electrode |
| Apparent coefficient | S_app = least-squares slope of σ × V_rec against ΔT with a free intercept, in mV/K. A positive value means the cold electrode is at the higher potential. |
| Cycles | Odd Event marks switch heating on, even marks switch it off, and the final mark ends the run. Cycle k spans [on_k, on_k+1), with heating [on_k, off_k) and cooling [off_k, on_k+1). If the final cooling period has no closing mark, it ends at the last recorded sample; no mark is ever added to the file. |
| Reported variability | Within-specimen statistics of repeated cycles; not independent specimen-to-specimen uncertainty |
| Mass fraction | x_i = m_i / Σ m_j from the weighed masses. A pure-component specimen has fractions 1 and 0 by identity; an unrecorded mass is shown as *Not recorded*, never estimated. |

**Interpretation limit:** the heating/cooling slopes describe a
protocol-dependent apparent dynamic response. They are **not validated
steady-state Seebeck coefficients**. Heating/cooling hysteresis and the choice of
fitting window matter.

## Reference measurements

For the verified IL1 75 % / IL2 25 % recording, the three whole-cycle apparent
coefficients are **+2.1696, +2.1801 and +2.2204 mV/K**, giving
**+2.1900 ± 0.0155 mV/K** (mean ± within-specimen SEM). The separately analyzed
reversed-lead recording gives **+2.2733 mV/K** under its declared polarity.

The five specimens of the ionic-liquid campaign (IL1 = Aliquat 336TG,
IL2 = [HMIM][TFSI]), with forward leads as the primary session:

| Specimen | x_IL1 | S_app, mean ± SEM (mV/K) | Note |
|---|---|---|---|
| IL1 0 / IL2 100 | 0 (pure) | −2.6434 ± 0.3703 | Initial test cycle excluded |
| IL1 25 / IL2 75 | 0.2396 | +2.0256 ± 0.0069 | |
| IL1 50 / IL2 50 | 0.4813 | +2.0187 ± 0.0769 | |
| IL1 75 / IL2 25 | 0.7587 | +2.1900 ± 0.0155 | |
| IL1 100 / IL2 0 | 1 (pure) | +1.5642 ± 0.0279 | Initial test cycle excluded |

These are reproduced analysis results under specific recording conditions, not
evidence of universal model accuracy or steady-state material performance.

**First optimization demonstration.** Maximizing the signed whole-cycle S_app
over x_IL1 from 0.2396 to 1 (four specimens; pure IL2 lies outside this domain),
with SEM-only noise and seed 0, the provisional candidate is x_IL1 = 0.6719
(predicted +2.204 ± 0.125 mV/K, model SD). The fitted length-scale is at its lower
bound, and two of four leave-one-out predictions fall inside the nominal 95 %
interval. This candidate has not been prepared or measured.

**XRD verification.** The XRD Analyzer is checked against synthetic RAW4 scans
with peaks of known position, width and area under Poisson noise: a layered phase
with c = 18.50 Å is recovered as 18.50 Å from both its (0 0 2) and (0 0 4)
reflections, within their fit standard errors. No measured XRD reference is
distributed with Latos. On a real scan, a 0.1 mm sample displacement alone shifts
d by far more than the fit standard error; this is why it is reported beside
every result.

## Data integrity and exports

- Original instrument files are opened read-only and identified by SHA-256.
- Latos checks for source-file changes before exporting, and refuses to write
  exports or experiment files into the folder that holds the original recordings.
- Unknown units and unexpected file layouts are reported rather than guessed or
  silently repaired.
- An experiment file records the SHA-256 of every attached recording. When it is
  reopened, a changed or missing recording is reported; values are never
  silently recalculated.
- Results export as per-cycle and summary CSV files, provenance JSON, and figures
  in PNG (300 dpi) and SVG.
- Frozen predictions are stored in the experiment file with a SHA-256 digest of
  their content; a prediction altered outside Latos is reported and no
  preparation sheet is written from it. Preparation sheets, like experiment
  files, are never written into the folder that holds the original recordings.
- XRD exports are refused inside the folder holding the original scan, and when
  the scan changed since it was read.

## Development roadmap

| Milestone | Purpose | Status |
|---|---|---|
| M1 | HIOKI measurement analysis and scientific desktop UI | **Complete** |
| M2 | Researcher-defined experiments, mixtures, specimen/measurement relationships, observation management | **Complete** |
| M3 | Gaussian-process modeling, uncertainty display and Bayesian acquisition | **Implemented**, awaiting review |
| M4 | Laboratory-ready next-experiment instructions, frozen predictions and prospective scoring | **Implemented**, awaiting review |
| M5.1 | XRD peak analysis (d-spacing, basal c) linked to experiments | **Implemented**, awaiting review |
| M6 | Windows installer, user guide and release | Planned |

Each milestone is scoped to a usable scientific deliverable. A milestone is
described as available only after it has been implemented and tested.

## Technology and development approach

Python, PySide6, NumPy, SciPy, scikit-learn, openpyxl and Matplotlib. Numerical
components use established scientific libraries rather than new implementations
of foundational algorithms. Latos runs locally, without a cloud service, a separate
backend server or a language model.

The project prioritizes scientific usefulness, transparent limitations and a
manageable development scope over production-grade infrastructure.
