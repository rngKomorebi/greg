"""
analysis_core.py — Neon calibration and dispersion analysis for GREG.

Authors
-------
Sarlote Simsone — original implementation:
    peak matching, dispersion analysis, Gaussian fitting, all six plot functions.
Sergei Kulkov (rngKomorebi) — integration, UI wiring, dark-theme styling.

Public API
----------
Calibration
    check_linearity(ref_wavelengths_nm, ref_pixels) → (a, b)
    match_peaks_to_neon(detected_pixels, ref_wavelengths_nm, ref_pixels, ...) → dict

Dispersion
    dispersion_neighbours(wavelengths_nm, peak_pixels) → (table, xmid, scales, mean)
    dispersion_all_pairs(wavelengths_nm, peak_pixels)  → (table, i_idx, j_idx,
                                                           xmid, dist_px, scales, mean)

Six plot functions — each returns a matplotlib Figure:
    plot_neighbour_scales(pkl_file, wavelengths_nm, peak_pixels, ...)   # A
    plot_allpair_scales(wavelengths_nm, peak_pixels, ...)               # B
    plot_scale_vs_separation(wavelengths_nm, peak_pixels, ...)          # C
    plot_ideal_spectrum(pkl_file, ideal_pixels, intensities, ...)       # D
    plot_linearity(pixels, wavelengths_nm, ...)                       # E
    plot_gaussian_fit(x, y, popt, ...)                                  # F

Export
    peak_rows(matched, unmatched_pixels, unmatched_lines, a, b, sensor_max) → list

Entry point
    run_neon_analysis(pkl_file, detected_pixels, ...) → dict
        (its "tables" key holds the data behind every plot, for export_core)

Figures are never shown (no plt.show()) and global rcParams are never mutated.
"""

from __future__ import annotations

import json
import pickle
import re
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from scipy.optimize import curve_fit

# ── Plot colour palettes (match the GREG UI themes) ───────────────────────────
# The light accents are darkened relative to the dark theme's: #FFD10F and
# #FF8C42 are thin-line colours chosen for a near-black canvas and wash out
# badly on white.
_PALETTES = {
    "dark": {
        "fig_bg": "#0e1117",
        "ax_bg": "#0e1117",
        "text": "#e5e2e1",
        "muted": "#bbcac1",
        "accent": "#42e5b0",
        "yellow": "#FFD10F",
        "orange": "#FF8C42",
        "grid": "#3c4a43",
    },
    "light": {
        "fig_bg": "#ffffff",
        "ax_bg": "#ffffff",
        "text": "#191c1e",
        "muted": "#45464d",
        "accent": "#10b981",
        "yellow": "#d97706",
        "orange": "#ea580c",
        "grid": "#c6c6cd",
    },
}

_C_FIG_BG = _PALETTES["dark"]["fig_bg"]
_C_AX_BG = _PALETTES["dark"]["ax_bg"]
_C_TEXT = _PALETTES["dark"]["text"]
_C_MUTED = _PALETTES["dark"]["muted"]
_C_ACCENT = _PALETTES["dark"]["accent"]
_C_YELLOW = _PALETTES["dark"]["yellow"]
_C_ORANGE = _PALETTES["dark"]["orange"]
_C_GRID = _PALETTES["dark"]["grid"]


def set_theme(theme: str = "dark") -> None:
    """Point the plot palette at "dark" or "light"; unknown names fall back to dark.

    Call this before building figures. The palette is module state, so a process
    serving several sessions at once would share whichever theme was set last —
    fine for a single-user app, and the alternative is threading a palette
    argument through every plotting function.
    """
    global _C_FIG_BG, _C_AX_BG, _C_TEXT, _C_MUTED, _C_ACCENT, _C_YELLOW
    global _C_ORANGE, _C_GRID
    palette = _PALETTES.get(theme, _PALETTES["dark"])
    _C_FIG_BG = palette["fig_bg"]
    _C_AX_BG = palette["ax_bg"]
    _C_TEXT = palette["text"]
    _C_MUTED = palette["muted"]
    _C_ACCENT = palette["accent"]
    _C_YELLOW = palette["yellow"]
    _C_ORANGE = palette["orange"]
    _C_GRID = palette["grid"]


# ─────────────────────────────────────────────────────────────────────────────
# Neon reference spectrum  {wavelength_nm: relative_intensity}
# Loaded from nist_neon.json (NIST ASD, 400–900 nm, air wavelengths).
# ─────────────────────────────────────────────────────────────────────────────
def _load_neon_reference() -> Dict[float, float]:
    json_path = Path(__file__).parent / "nist_neon.json"
    with open(json_path, encoding="utf-8") as fh:
        data = json.load(fh)
    return {
        float(wl): float(intensity) for wl, intensity in data["neon_lines"]
    }


NEON_REFERENCE_SPECTRUM: Dict[float, float] = _load_neon_reference()

# Hardcoded reference wavelengths that anchor the two-point pixel→wavelength
# display conversion used when plot functions receive ref_pixels.
_REF_WL1, _REF_WL2 = 638.299, 640.2248


# ─────────────────────────────────────────────────────────────────────────────
# Signal processing
# ─────────────────────────────────────────────────────────────────────────────
def _gaussian_model(x, *p):
    """N Gaussians + constant background.  p = [A1, mu1, s1, …, c]."""
    c = p[-1]
    y = np.full_like(x, c, dtype=float)
    for i in range(0, len(p) - 1, 3):
        A, mu, s = p[i], p[i + 1], p[i + 2]
        y += A * np.exp(-0.5 * ((x - mu) / s) ** 2)
    return y


def _initial_sigma(x, y, peak, c0: float, max_sigma_px: float) -> float:
    """Starting σ for one peak, from its width at half maximum.

    Counts the samples around the peak that stay above half its height and
    converts that width to σ. The starting point matters a great deal: lines
    on these sensors are often only one or two pixels wide, and starting the
    fit at a σ many times too large left it crawling through thousands of
    iterations, or giving up entirely when many peaks were fitted at once.
    """
    i = int(np.argmin(np.abs(x - peak)))
    half = c0 + 0.5 * (y[i] - c0)
    lo = hi = i
    while lo > 0 and y[lo - 1] > half:
        lo -= 1
    while hi < len(y) - 1 and y[hi + 1] > half:
        hi += 1
    dx = float(np.median(np.diff(x))) if len(x) > 1 else 1.0
    fwhm = (hi - lo + 1) * abs(dx)
    return float(np.clip(fwhm / 2.355, 0.5 * abs(dx), 0.5 * max_sigma_px))


def fit_gaussians(
    x,
    y,
    peak_pixels: List[float],
    max_sigma_px: float = 30.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit N Gaussians + constant background to (x, y), anchored at peak_pixels.

    Returns
    -------
    sigmas : 1-D array of per-peak σ values in pixels
    popt   : full parameter vector [A1, mu1, s1, …, c]
    perr   : 1-σ uncertainties of popt, √diag(covariance); inf where the fit
             leaves a parameter unconstrained

    The model samples each Gaussian at the pixel centre. That is only accurate
    while σ is well above half a pixel; for narrower lines the fitted σ depends
    on where the line falls within its pixel and should not be read as the
    optical line width.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    min_A = 20.0
    c0 = float(np.median(y))

    p0, lower, upper = [], [], []
    for peak in peak_pixels:
        A0 = max(float(y[np.argmin(np.abs(x - peak))] - c0), min_A)
        s0 = _initial_sigma(x, y, peak, c0, max_sigma_px)
        p0 += [A0, float(peak), s0]
        lower += [0.0, x.min(), 0.1]
        upper += [np.inf, x.max(), max_sigma_px]
    p0 += [c0]
    lower += [-np.inf]
    upper += [np.inf]

    popt, pcov = curve_fit(
        _gaussian_model, x, y, p0=p0, bounds=(lower, upper), maxfev=20000
    )
    perr = np.sqrt(np.clip(np.diag(pcov), 0.0, None))
    sigmas = np.array([popt[i + 2] for i in range(0, len(popt) - 1, 3)])
    return sigmas, popt, perr


# ─────────────────────────────────────────────────────────────────────────────
# Calibration
# ─────────────────────────────────────────────────────────────────────────────
def check_linearity(ref_wavelengths_nm, ref_pixels) -> Tuple[float, float]:
    """Fit wavelength = a·pixel + b from ≥2 reference pairs.

    Returns
    -------
    (a, b) : slope (nm/pixel) and intercept (nm)
    """
    wl = np.asarray(ref_wavelengths_nm, dtype=float)
    px = np.asarray(ref_pixels, dtype=float)
    if len(wl) < 2:
        raise ValueError("At least two reference points are required.")
    if wl.size != px.size:
        raise ValueError(
            "ref_wavelengths_nm and ref_pixels must be the same length."
        )
    a, b = np.polyfit(px, wl, 1)
    return float(a), float(b)


def match_peaks_to_neon(
    detected_pixels,
    ref_wavelengths_nm,
    ref_pixels,
    reference_spectrum: Optional[Dict[float, float]] = None,
    tolerance_px: float = 5.0,
    n_iterations: int = 3,
) -> Tuple[dict, list, dict, float, float]:
    """Match detected pixel positions to known Neon emission lines.

    Starts from a two-point seed calibration, then iteratively refines it
    using the growing set of matched peaks.

    Parameters
    ----------
    detected_pixels    : pixel positions of all visible peaks
    ref_wavelengths_nm : two wavelengths whose pixel positions are known
    ref_pixels         : pixel positions matching ref_wavelengths_nm (same order)
    reference_spectrum : {wavelength_nm: intensity}; defaults to NEON_REFERENCE_SPECTRUM
    tolerance_px       : maximum pixel residual to accept a peak–line match
    n_iterations       : calibration refinement iterations

    Returns
    -------
    matched          : {pixel: {wavelength_nm, intensity, pred_pixel, delta_px}}
    unmatched_pixels : detected pixels with no Neon match
    unmatched_lines  : Neon lines not matched to any detected peak
    a, b             : final calibration coefficients (wavelength = a·pixel + b)
    """
    if reference_spectrum is None:
        reference_spectrum = NEON_REFERENCE_SPECTRUM

    a, b = check_linearity(ref_wavelengths_nm, ref_pixels)
    matched: dict = {}
    used_wavelengths: set = set()

    for _ in range(n_iterations):
        predicted = {wl: (wl - b) / a for wl in reference_spectrum}
        detected = sorted(detected_pixels)
        matched = {}
        used_wavelengths = set()

        for px in detected:
            best_wl, best_dist, best_pred = None, float("inf"), None
            for wl, pred_px in predicted.items():
                if wl in used_wavelengths:
                    continue
                dist = abs(px - pred_px)
                if dist < best_dist and dist <= tolerance_px:
                    best_dist, best_wl, best_pred = dist, wl, pred_px
            if best_wl is not None:
                matched[float(px)] = {
                    "wavelength_nm": best_wl,
                    "intensity": reference_spectrum[best_wl],
                    "pred_pixel": best_pred,
                    "delta_px": float(px) - best_pred,
                }
                used_wavelengths.add(best_wl)

        if len(matched) >= 2:
            a, b = check_linearity(
                [v["wavelength_nm"] for v in matched.values()],
                list(matched.keys()),
            )

    unmatched_pixels = [
        px for px in detected_pixels if float(px) not in matched
    ]
    unmatched_lines = {
        wl: reference_spectrum[wl]
        for wl in reference_spectrum
        if wl not in used_wavelengths
    }
    return matched, unmatched_pixels, unmatched_lines, a, b


# ─────────────────────────────────────────────────────────────────────────────
# Dispersion analysis
# ─────────────────────────────────────────────────────────────────────────────
def _sort_by_wavelength(
    wavelengths_nm, peak_pixels
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (wavelengths, pixels) both sorted by ascending wavelength."""
    wl = np.asarray(wavelengths_nm, dtype=float)
    px = np.asarray(peak_pixels, dtype=float)
    if wl.size != px.size:
        raise ValueError(
            "wavelengths_nm and peak_pixels must be the same length."
        )
    order = np.argsort(wl)
    return wl[order], px[order]


def dispersion_neighbours(
    wavelengths_nm, peak_pixels
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute nm/pixel scale between every consecutive (neighbouring) peak pair.

    Returns
    -------
    table      : array (N-1, 8) — [i, j, px_i, px_j, wl_i, wl_j, scale, xmid]
    xmid       : midpoint pixel of each pair
    scales     : nm/pixel for each pair
    mean_scale : mean over all pairs
    """
    wl, px = _sort_by_wavelength(wavelengths_nm, peak_pixels)
    rows = []
    for i in range(len(px) - 1):
        scale = abs((wl[i + 1] - wl[i]) / (px[i + 1] - px[i]))
        xmid = 0.5 * (px[i] + px[i + 1])
        rows.append(
            (i + 1, i + 2, px[i], px[i + 1], wl[i], wl[i + 1], scale, xmid)
        )
    table = np.array(rows, dtype=float)
    scales = table[:, 6]
    xmid = table[:, 7]
    mean_scale = float(np.mean(scales)) if len(scales) else float("nan")
    return table, xmid, scales, mean_scale


def dispersion_all_pairs(wavelengths_nm, peak_pixels) -> Tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    float,
]:
    """Compute nm/pixel scale for every combination of peak pairs.

    Returns
    -------
    table      : array (M, 9) — [i, j, px_i, px_j, wl_i, wl_j, scale, xmid, dist_px]
    i_idx      : first-peak index for each row
    j_idx      : second-peak index for each row
    xmid       : midpoint pixel of each pair
    dist_px    : inter-peak distance in pixels
    scales     : nm/pixel for each pair
    mean_scale : mean over all pairs
    """
    wl, px = _sort_by_wavelength(wavelengths_nm, peak_pixels)
    rows = []
    for i, j in combinations(range(len(px)), 2):
        scale = abs((wl[j] - wl[i]) / (px[j] - px[i]))
        xmid = 0.5 * (px[i] + px[j])
        rows.append(
            (i, j, px[i], px[j], wl[i], wl[j], scale, xmid, abs(px[j] - px[i]))
        )
    table = np.array(rows, dtype=float)
    i_idx = table[:, 0].astype(int)
    j_idx = table[:, 1].astype(int)
    scales = table[:, 6]
    xmid = table[:, 7]
    dist_px = table[:, 8]
    mean_scale = float(np.mean(scales)) if len(scales) else float("nan")
    return table, i_idx, j_idx, xmid, dist_px, scales, mean_scale


def _ideal_pixels(
    wavelengths_nm,
    peak_pixels,
    mean_scale: Optional[float] = None,
    round_to_int: bool = True,
) -> List[float]:
    """Predict where peaks would fall under perfectly uniform dispersion.

    Anchors at the lowest-wavelength observed pixel and steps forward using
    mean_scale. If mean_scale is None it is computed from neighbours.
    """
    if mean_scale is None:
        mean_scale = dispersion_neighbours(wavelengths_nm, peak_pixels)[-1]
    wl, px = _sort_by_wavelength(wavelengths_nm, peak_pixels)
    sign = -1.0 if px[-1] < px[0] else 1.0
    signed_scale = sign * abs(mean_scale)

    ideal = np.empty_like(wl, dtype=float)
    ideal[0] = float(px[0])
    for i in range(1, len(wl)):
        ideal[i] = ideal[i - 1] + (wl[i] - wl[i - 1]) / signed_scale
    if round_to_int:
        ideal = np.round(ideal, 0)

    # Return in the original (unsorted) input order
    wl_in = np.asarray(wavelengths_nm, dtype=float)
    out = np.empty_like(wl_in, dtype=float)
    out[np.argsort(wl_in)] = ideal
    return out.tolist()


# ─────────────────────────────────────────────────────────────────────────────
# Figure utilities (private)
# ─────────────────────────────────────────────────────────────────────────────
class _MissingClass:
    """Stand-in for a pickled object whose class greg cannot import.

    Accepts whatever arguments and state the pickle gives it, so the rest of
    the figure still loads.
    """

    def __init__(self, *args, **kwargs):
        pass


class _TolerantUnpickler(pickle.Unpickler):
    """Unpickler that replaces classes from packages greg lacks with stand-ins.

    daplis saves figures with whatever styling it uses at the time, for
    example a layout engine from komorebi_mpl. Those objects only style the
    figure; the data greg reads (lines, legend) never depends on them.
    """

    def find_class(self, module, name):
        try:
            return super().find_class(module, name)
        except (ImportError, AttributeError):
            return type(name, (_MissingClass,), {"__module__": module})


def _load_pickle_fig(pkl_file) -> plt.Figure:
    """Return a matplotlib Figure from a file path or a BytesIO object."""
    if hasattr(pkl_file, "read"):
        pkl_file.seek(0)
        fig = _TolerantUnpickler(pkl_file).load()
    else:
        with open(pkl_file, "rb") as fh:
            fig = _TolerantUnpickler(fh).load()
    # A layout engine whose class was missing cannot run: drop it and keep
    # the axes where the figure was saved with them.
    if isinstance(getattr(fig, "_layout_engine", None), _MissingClass):
        fig._layout_engine = None
    return fig


def _legend_pixel(label: str) -> Optional[float]:
    """Pixel position named in one legend label, or None if there is none.

    Labels like "Peak at 19, Rate: 29.94 kHz" give the number after "peak at".
    Labels without that phrase fall back to the largest numeric token in
    [10, 4096] (covers any real detector width).
    """
    m = re.search(r"peak\s*(?:at)?\s*:?\s*(\d+(?:\.\d+)?)", label, re.I)
    if m and 0.0 <= float(m.group(1)) <= 4096.0:
        return float(m.group(1))
    candidates = [
        float(t)
        for t in re.findall(r"\b\d+(?:\.\d+)?\b", label)
        if 10.0 <= float(t) <= 4096.0
    ]
    return max(candidates) if candidates else None


def extract_peaks_from_legend(pkl_file) -> List[dict]:
    """Peaks named in the legend labels of a pickled figure, with their signal.

    Returns one dict per distinct pixel, sorted by pixel:
    {pixel, signal, label}. signal is the sensor trace's value at the nearest
    sample (NaN if the figure has no trace), so peaks can be compared by height.
    """
    fig = _load_pickle_fig(pkl_file)
    try:
        found: Dict[float, str] = {}
        for ax in fig.axes:
            leg = ax.get_legend()
            if leg is None:
                continue
            for text_obj in leg.get_texts():
                label = text_obj.get_text()
                px = _legend_pixel(label)
                if px is not None and px not in found:
                    found[px] = label

        x = y = None
        lines = [ln for ax in fig.axes for ln in ax.lines
                 if ln.get_xdata() is not None and len(ln.get_xdata())]
        if lines:
            ln = max(lines, key=lambda l: len(l.get_xdata()))
            x = np.asarray(ln.get_xdata(), float)
            y = np.asarray(ln.get_ydata(), float)
    finally:
        plt.close(fig)

    rows = []
    for px in sorted(found):
        signal = (float(y[np.argmin(np.abs(x - px))])
                  if x is not None else float("nan"))
        rows.append({"pixel": px, "signal": signal, "label": found[px]})
    return rows


def extract_pixels_from_legend(pkl_file) -> List[float]:
    """Peak pixel positions from the legend labels, de-duplicated and sorted."""
    return [r["pixel"] for r in extract_peaks_from_legend(pkl_file)]


def flag_close_peaks(
    pixels, signals, min_sep_px: float
) -> List[Optional[float]]:
    """Find peaks that are probably the same line counted twice.

    Peaks whose consecutive gaps are all <= min_sep_px form one group; the
    strongest peak in each group is kept. Returns, per input peak, None when it
    is kept, or the pixel of the stronger peak it duplicates. NaN signals rank
    lowest. min_sep_px <= 0 disables grouping.
    """
    px = np.asarray(pixels, float)
    sig = np.nan_to_num(np.asarray(signals, float), nan=-np.inf)
    out: List[Optional[float]] = [None] * len(px)
    if min_sep_px <= 0 or len(px) < 2:
        return out

    order = np.argsort(px)
    groups, current = [], [order[0]]
    for prev, cur in zip(order[:-1], order[1:]):
        if px[cur] - px[prev] <= min_sep_px:
            current.append(cur)
        else:
            groups.append(current)
            current = [cur]
    groups.append(current)

    for g in groups:
        if len(g) < 2:
            continue
        keep = max(g, key=lambda i: sig[i])
        for i in g:
            if i != keep:
                out[i] = float(px[keep])
    return out


def _isolate_sensor_axis(fig: plt.Figure) -> plt.Axes:
    """Keep only the data-richest axis in fig; remove all others.

    "Richest" is defined as the axis whose lines contain the most data points.
    Returns the kept axis.
    """
    best_ax = max(
        fig.axes,
        key=lambda ax: sum(
            len(ln.get_xdata())
            for ln in ax.lines
            if ln.get_xdata() is not None
        ),
    )
    for ax in list(fig.axes):
        if ax is not best_ax:
            fig.delaxes(ax)
    return best_ax


def _remap_to_wavelength(ax: plt.Axes, ref_pixels) -> None:
    """Convert every line's x-data from pixels to wavelengths (in-place).

    Uses the two-point linear calibration anchored at _REF_WL1 / _REF_WL2,
    with the pixel positions given by ref_pixels[0] and ref_pixels[1].
    """
    a = (_REF_WL2 - _REF_WL1) / (ref_pixels[1] - ref_pixels[0])
    b = _REF_WL1 - a * ref_pixels[0]
    for ln in ax.lines:
        px = np.asarray(ln.get_xdata(), float)
        ln.set_xdata(a * px + b)
    ax.relim()
    ax.autoscale_view()


def _px_to_wl(pixels, ref_pixels) -> np.ndarray:
    """Map pixel array to wavelengths using the two-point display calibration."""
    a = (_REF_WL2 - _REF_WL1) / (ref_pixels[1] - ref_pixels[0])
    b = _REF_WL1 - a * ref_pixels[0]
    return a * np.asarray(pixels, float) + b


def _wl_decreases_with_pixel(ref_pixels) -> bool:
    """True when the two-point calibration runs right-to-left on the sensor.

    _REF_WL1 < _REF_WL2, so the wavelength falls with pixel number exactly
    when ref_pixels[0] > ref_pixels[1].
    """
    return (_REF_WL2 - _REF_WL1) / (ref_pixels[1] - ref_pixels[0]) < 0


def _match_pixel_orientation(ax: plt.Axes, ref_pixels) -> None:
    """Keep the layout of the pixel plot on a wavelength x-axis.

    Every line stays where it is on the sensor (pixel) plot; only the
    direction of the wavelength numbers follows the reference pixels. When
    the wavelength falls with pixel number, the axis runs high to low from
    left to right.
    """
    if _wl_decreases_with_pixel(ref_pixels):
        ax.invert_xaxis()


def _normalise_arrays(ys) -> Tuple[List[np.ndarray], float]:
    """Subtract the joint median background and scale every array to the joint max.

    Returns the normalised arrays (unchanged copies if the max is not positive)
    and the max used.
    """
    ys = [np.asarray(y, float) for y in ys]
    all_y = np.concatenate(ys) if ys else np.array([])
    background = float(np.nanmedian(all_y)) if all_y.size else 0.0
    y_max = max(
        (float(np.nanmax(y - background)) for y in ys if y.size),
        default=0.0,
    )
    if y_max > 0:
        ys = [(y - background) / y_max for y in ys]
    return ys, y_max


def _normalize_lines(ax: plt.Axes) -> float:
    """Subtract median background and normalise all lines to their joint max."""
    normed, y_max = _normalise_arrays([ln.get_ydata() for ln in ax.lines])
    if y_max > 0:
        for ln, y in zip(ax.lines, normed):
            ln.set_ydata(y)
    return y_max


def _sensor_lines(pkl_file) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Return (x, y) of every line on the data-richest axis of a pickled figure."""
    fig = _load_pickle_fig(pkl_file)
    try:
        ax = _isolate_sensor_axis(fig)
        return [
            (np.asarray(ln.get_xdata(), float), np.asarray(ln.get_ydata(), float))
            for ln in ax.lines
        ]
    finally:
        plt.close(fig)


def _ideal_gaussians(
    ideal_pixels,
    intensities,
    sigma_px: float,
    window: int,
    sensor_range: Tuple[int, int],
) -> List[Tuple[float, float, np.ndarray, np.ndarray]]:
    """Build the idealised Neon Gaussians drawn in the ideal-spectrum plot.

    Peaks outside sensor_range are dropped; amplitudes are the line intensities
    normalised to the strongest one kept. Returns (x0, amp, xs_px, ys) per peak,
    sorted by pixel.
    """
    ideal_px = np.asarray(ideal_pixels, dtype=float)
    amps = np.asarray(intensities, dtype=float)
    in_range = (ideal_px >= sensor_range[0]) & (ideal_px <= sensor_range[1])
    ideal_px, amps = ideal_px[in_range], amps[in_range]
    amps = amps / float(np.max(amps))
    order = np.argsort(ideal_px)
    ideal_px, amps = ideal_px[order], amps[order]

    out = []
    for x0, amp in zip(ideal_px, amps):
        xs_px = np.arange(
            int(np.floor(x0 - window)),
            int(np.ceil(x0 + window)) + 1,
            dtype=float,
        )
        ys = amp * np.exp(-0.5 * ((xs_px - x0) / sigma_px) ** 2)
        out.append((float(x0), float(amp), xs_px, ys))
    return out


def _apply_theme_style(fig: plt.Figure, *axes: plt.Axes) -> None:
    """Apply the active GREG palette to a figure and its axes in-place."""
    fig.set_facecolor(_C_FIG_BG)
    for ax in axes:
        ax.set_facecolor(_C_AX_BG)
        ax.tick_params(colors=_C_TEXT, which="both")
        for spine in ax.spines.values():
            spine.set_color(_C_TEXT)
        ax.xaxis.label.set_color(_C_TEXT)
        ax.yaxis.label.set_color(_C_TEXT)
        ax.title.set_color(_C_TEXT)
        for txt in ax.texts:
            txt.set_color(_C_TEXT)
            bp = txt.get_bbox_patch()
            if bp is not None:
                bp.set_facecolor(_C_FIG_BG)
                bp.set_edgecolor(_C_MUTED)
        leg = ax.get_legend()
        if leg:
            leg.get_frame().set_facecolor(_C_FIG_BG)
            leg.get_frame().set_edgecolor(_C_MUTED)
            for text in leg.get_texts():
                text.set_color(_C_TEXT)


def _annotate_sigma_labels(
    ax: plt.Axes,
    popt,
    scale_nm_per_px: Optional[float] = None,
    max_rows: Optional[int] = None,
) -> None:
    """Place collision-avoiding σ annotation boxes above each Gaussian peak."""
    fig = ax.figure
    if not isinstance(fig.canvas, FigureCanvasAgg):
        FigureCanvasAgg(fig)
    fig.canvas.draw()
    renderer = fig.canvas.renderer
    axes_bb = ax.get_window_extent(renderer=renderer)

    xlo, xhi = ax.get_xlim()
    ylo, yhi = ax.get_ylim()
    xr = (xhi - xlo) or 1.0
    yr = (yhi - ylo) or 1.0
    n = (len(popt) - 1) // 3
    c = float(popt[-1])  # background offset
    if max_rows is None:
        max_rows = max(8, n * 2)

    peaks = sorted(
        (float(popt[3 * i + 1]), float(popt[3 * i + 2]), float(popt[3 * i]))
        for i in range(n)
    )
    fs = 0.85 * plt.rcParams["font.size"]
    dy, offset = 0.09, 0.04 * xr
    placed: list = []
    box_style = dict(
        boxstyle="round,pad=0.25", fc=_C_FIG_BG, ec=_C_MUTED, alpha=0.88
    )

    for mu, sigma, A in peaks:
        if not np.isfinite(mu):
            continue
        sigma_px = abs(sigma) if np.isfinite(sigma) else np.nan
        if scale_nm_per_px is not None and np.isfinite(sigma_px):
            label = rf"$\sigma={sigma_px * abs(scale_nm_per_px):.3f}\,\mathrm{{nm}}$"
        else:
            label = (
                rf"$\sigma={sigma_px:.3f}\,\mathrm{{px}}$"
                if np.isfinite(sigma_px)
                else r"$\sigma=?$"
            )
        x_frac = float(np.clip((mu + offset - xlo) / xr, 0.03, 0.97))
        # Start search just above the Gaussian peak; try higher rows on collision
        y0_peak = float(np.clip((A + c - ylo) / yr + 0.04, 0.05, 0.95))

        kept = False
        for row in range(max_rows):
            txt = ax.text(
                x_frac,
                y0_peak + row * dy,
                label,
                transform=ax.transAxes,
                ha="center",
                va="top",
                fontsize=fs,
                bbox=box_style,
                zorder=20,
                clip_on=True,
                rotation=90,
            )
            fig.canvas.draw()
            bb = txt.get_window_extent(renderer=renderer).expanded(1.02, 1.15)
            inside = (
                bb.x0 >= axes_bb.x0 + 4
                and bb.x1 <= axes_bb.x1 - 4
                and bb.y0 >= axes_bb.y0 + 4
                and bb.y1 <= axes_bb.y1 - 4
            )
            if inside and not any(bb.overlaps(p) for p in placed):
                placed.append(bb)
                kept = True
                break
            txt.remove()

        if not kept:
            txt = ax.text(
                x_frac,
                y0_peak + (max_rows - 1) * dy,
                label,
                transform=ax.transAxes,
                ha="center",
                va="top",
                fontsize=fs,
                bbox=box_style,
                zorder=20,
                clip_on=True,
            )
            fig.canvas.draw()
            placed.append(
                txt.get_window_extent(renderer=renderer).expanded(1.02, 1.15)
            )


# ─────────────────────────────────────────────────────────────────────────────
# Plot A — neighbour nm/px scale overlaid on sensor population figure
# ─────────────────────────────────────────────────────────────────────────────
def plot_neighbour_scales(
    pkl_file,
    wavelengths_nm,
    peak_pixels,
    scale_ylim=None,
    ref_pixels=None,
) -> Tuple[plt.Figure, dict]:
    """Load the sensor-population figure and overlay nm/px scale between neighbours.

    The original pickled figure is preserved as-is (axes labels, x-axis units).
    A second y-axis on the right shows the nm/px scale scatter and mean line.

    Returns
    -------
    fig  : matplotlib Figure
    data : {"neighbour_table": ndarray, "mean_scale_neighbours": float}
    """
    fig = _load_pickle_fig(pkl_file)
    fig.set_size_inches(16, 10)
    with plt.rc_context({"font.size": 30}):
        ax_ph = _isolate_sensor_axis(fig)
        leg = ax_ph.get_legend()
        if leg:
            leg.remove()

        # Add scale axis on the right — leave the original axis completely untouched
        ax_scale = ax_ph.twinx()
        ax_scale.set_ylabel("Scale (nm/pixel)")

        table, xmid, scales, mean_scale = dispersion_neighbours(
            wavelengths_nm, peak_pixels
        )
        ax_scale.scatter(
            xmid,
            scales,
            marker="X",
            s=60,
            color=_C_ACCENT,
            alpha=0.85,
            zorder=5,
        )
        ax_scale.axhline(
            mean_scale,
            color=_C_YELLOW,
            linestyle="--",
            linewidth=2,
            label=f"Mean {mean_scale:.3f} nm/px",
        )
        if scale_ylim is not None:
            ax_scale.set_ylim(*scale_ylim)
        ax_scale.set_title("Neighbour nm/px scale (midpoint between peaks)")
        ax_scale.legend(loc="best", frameon=True)
        _apply_theme_style(fig, ax_ph, ax_scale)
        fig.tight_layout()
    return fig, {"neighbour_table": table, "mean_scale_neighbours": mean_scale}


# ─────────────────────────────────────────────────────────────────────────────
# Plot B — nm/px scale for all peak pairs, coloured by first-peak index
# ─────────────────────────────────────────────────────────────────────────────
def plot_allpair_scales(
    wavelengths_nm,
    peak_pixels,
    scale_ylim=None,
) -> Tuple[plt.Figure, dict]:
    """Scatter nm/px for every peak combination, grouped by first peak (colour-coded).

    Returns
    -------
    fig  : matplotlib Figure
    data : {"all_pairs_table": ndarray, "mean_scale_all_pairs": float}
    """
    table, i_idx, _, xmid, _, scales, mean_scale = dispersion_all_pairs(
        wavelengths_nm, peak_pixels
    )
    _, px_sorted = _sort_by_wavelength(wavelengths_nm, peak_pixels)
    n_groups = len(px_sorted) - 1
    colors = [
        plt.get_cmap("cool")(k)
        for k in np.linspace(0.1, 0.9, max(n_groups, 1))
    ]

    with plt.rc_context({"font.size": 30}):
        fig, ax = plt.subplots(figsize=(16, 10), constrained_layout=False)
        for i in range(n_groups):
            mask = i_idx == i
            ax.scatter(
                xmid[mask],
                scales[mask],
                marker="X",
                s=60,
                color=colors[i],
                alpha=0.85,
                label=f"Peak at {px_sorted[i]:.0f}",
            )
        ax.axhline(
            mean_scale,
            color=_C_YELLOW,
            linestyle="--",
            linewidth=2,
            label=f"Mean {mean_scale:.3f} nm/px",
        )
        ax.set_xlabel("Pixel number (-)  [pair midpoint]")
        ax.set_ylabel("Scale (nm/pixel)")
        ax.set_title("nm/px scale — coloured by first peak in pair")
        if scale_ylim is not None:
            ax.set_ylim(*scale_ylim)
        ax.legend(loc="best", frameon=True)
        _apply_theme_style(fig, ax)
        fig.tight_layout()
    return fig, {"all_pairs_table": table, "mean_scale_all_pairs": mean_scale}


# ─────────────────────────────────────────────────────────────────────────────
# Plot C — nm/px scale vs inter-peak pixel separation
# ─────────────────────────────────────────────────────────────────────────────
def plot_scale_vs_separation(
    wavelengths_nm,
    peak_pixels,
    scale_ylim=None,
) -> Tuple[plt.Figure, dict]:
    """Scatter nm/px vs pixel distance between peaks (uniformity check).

    Returns
    -------
    fig  : matplotlib Figure
    data : {"all_pairs_table": ndarray, "mean_scale_all_pairs": float}
    """
    table, _, _, _, dist_px, scales, mean_scale = dispersion_all_pairs(
        wavelengths_nm, peak_pixels
    )
    with plt.rc_context({"font.size": 30}):
        fig, ax = plt.subplots(figsize=(16, 10))
        ax.scatter(
            dist_px, scales, marker="X", s=60, color=_C_ACCENT, alpha=0.85
        )
        ax.axhline(
            mean_scale,
            color=_C_YELLOW,
            linestyle="--",
            linewidth=2,
            label=f"Mean {mean_scale:.3f} nm/px",
        )
        ax.set_xlabel("Distance between peaks (pixels)")
        ax.set_ylabel("Scale (nm/pixel)")
        ax.set_title("nm/px scale as a function of distance between peaks")
        if scale_ylim is not None:
            ax.set_ylim(*scale_ylim)
        ax.legend(loc="best", frameon=True)
        _apply_theme_style(fig, ax)
        fig.tight_layout()
    return fig, {"all_pairs_table": table, "mean_scale_all_pairs": mean_scale}


# ─────────────────────────────────────────────────────────────────────────────
# Plot D — idealised Neon spectrum overlaid on sensor population figure
# ─────────────────────────────────────────────────────────────────────────────
def plot_ideal_spectrum(
    pkl_file,
    ideal_pixels,
    intensities,
    sigma_px: float = 2.5,
    window: int = 12,
    ideal_color: Optional[str] = None,
    sensor_range: Tuple[int, int] = (0, 255),
    ref_pixels=None,
) -> plt.Figure:
    """Overlay idealised Neon Gaussians on the normalised sensor-population figure.

    The measured data is median-subtracted and normalised to its joint peak.
    Ideal Gaussian amplitudes are proportional to Neon line intensities.

    Returns
    -------
    fig : matplotlib Figure
    """
    # Resolved here, not as a default, so it follows the palette set_theme picked.
    if ideal_color is None:
        ideal_color = _C_ORANGE
    fig = _load_pickle_fig(pkl_file)
    fig.set_size_inches(16, 10)
    with plt.rc_context({"font.size": 30}):
        ax = _isolate_sensor_axis(fig)
        leg = ax.get_legend()
        if leg:
            leg.remove()

        # Re-label the original lines so they appear in the new combined legend
        for i, ln in enumerate(ax.lines):
            ln.set_label("Measured" if i == 0 else "_nolegend_")

        use_wl = ref_pixels is not None and len(ref_pixels) >= 2
        if use_wl:
            _remap_to_wavelength(ax, ref_pixels)
            _match_pixel_orientation(ax, ref_pixels)
        _normalize_lines(ax)

        gaussians = _ideal_gaussians(
            ideal_pixels, intensities, sigma_px, window, sensor_range
        )
        for i, (_, _, xs_px, ys) in enumerate(gaussians):
            xs_plot = _px_to_wl(xs_px, ref_pixels) if use_wl else xs_px
            ax.plot(
                xs_plot,
                ys,
                linewidth=3,
                color=ideal_color,
                label="NIST" if i == 0 else "_nolegend_",
            )

        ax.set_xlabel("Wavelength (nm)" if use_wl else "Pixel number (-)")
        ax.set_ylabel("Normalised intensity (-)")
        ax.set_ylim(-0.05, 1.05)
        ax.set_title("NIST values vs measured data")
        ax.legend(loc="best", frameon=True)
        _apply_theme_style(fig, ax)
        fig.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Plot E — linear wavelength calibration fit + residuals
# ─────────────────────────────────────────────────────────────────────────────
def plot_linearity(
    pixels,
    wavelengths_nm,
) -> Tuple[plt.Figure, dict]:
    """Linear fit of wavelength vs pixel with a residuals sub-panel.

    Returns
    -------
    fig  : matplotlib Figure
    data : {"a_nm_per_pixel": float, "b_nm": float, "delta_lambda_nm": ndarray}
    """
    px = np.asarray(pixels, dtype=float)
    wl = np.asarray(wavelengths_nm, dtype=float)
    if px.size != wl.size:
        raise ValueError("pixels and wavelengths_nm must be the same length.")
    order = np.argsort(px)
    px, wl = px[order], wl[order]

    a, b = np.polyfit(px, wl, 1)
    residuals = wl - (a * px + b)
    px_dense = np.linspace(px.min(), px.max(), 500)

    with plt.rc_context({"font.size": 30}):
        fig, (ax_top, ax_bot) = plt.subplots(
            2,
            1,
            figsize=(16, 10),
            sharex=True,
            gridspec_kw={"height_ratios": [3, 1]},
        )
        ax_top.scatter(px, wl, s=60, marker="X", color=_C_ACCENT, label="Data")
        ax_top.plot(
            px_dense,
            a * px_dense + b,
            color=_C_YELLOW,
            linewidth=2,
            label=f"Fit  a={a:.3f} nm/px",
        )
        ax_top.set_ylabel("Wavelength (nm)")
        ax_top.legend(loc="best", frameon=True)
        ax_top.set_title("Linearity", pad=28)

        ax_bot.axhline(0.0, color=_C_MUTED, linewidth=1)
        ax_bot.scatter(px, residuals, s=60, marker="X", color=_C_ACCENT)
        ax_bot.set_xlabel("Pixel number (-)")
        ax_bot.set_ylabel(r"$\Delta\lambda$ (nm)")
        ax_bot.set_title("Residuals from linear fit")
        _apply_theme_style(fig, ax_top, ax_bot)
        fig.tight_layout()
    return fig, {
        "a_nm_per_pixel": float(a),
        "b_nm": float(b),
        "delta_lambda_nm": residuals,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Plot F — multi-Gaussian fit with σ annotations
# ─────────────────────────────────────────────────────────────────────────────
def plot_gaussian_fit(
    x,
    y,
    popt,
    scale_nm_per_px: Optional[float] = None,
    ref_pixels=None,
) -> plt.Figure:
    """Plot raw sensor data against the multi-Gaussian fit, annotating each peak's σ.

    Returns
    -------
    fig : matplotlib Figure
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    use_wl = ref_pixels is not None and len(ref_pixels) >= 2

    with plt.rc_context({"font.size": 30}):
        fig, ax = plt.subplots(figsize=(16, 10), constrained_layout=False)
        x_plot = _px_to_wl(x, ref_pixels) if use_wl else x
        xlabel = "Wavelength (nm)" if use_wl else "Pixel number (-)"

        y_fit = _gaussian_model(x, *popt)
        ax.plot(
            x_plot,
            y,
            marker="X",
            linewidth=1.5,
            markersize=3,
            color=_C_ACCENT,
            label="data",
        )
        ax.plot(x_plot, y_fit, color=_C_YELLOW, linewidth=2.5, label="fit")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Counts (-)")
        ax.legend(
            loc="lower center",
            frameon=True,
            ncol=2,
            bbox_to_anchor=(0.5, 1.0),
            borderaxespad=0.5,
        )

        # Remap popt peak centres to wavelength space before annotating.
        # Flip first: the σ labels are placed from the final x-limits.
        popt_ann = list(popt)
        if use_wl:
            _match_pixel_orientation(ax, ref_pixels)
            for i in range(0, len(popt) - 1, 3):
                popt_ann[i + 1] = float(
                    _px_to_wl([popt[i + 1]], ref_pixels)[0]
                )
        _annotate_sigma_labels(ax, popt_ann, scale_nm_per_px=scale_nm_per_px)

        ax.set_ylim(0, max(float(np.max(y)), float(np.max(y_fit))) * 1.1)
        _apply_theme_style(fig, ax)
        fig.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Data export — the numbers behind each plot, as plain column tables
# ─────────────────────────────────────────────────────────────────────────────
PEAK_DETECTED = "detected"
PEAK_NO_MATCH = "detected_no_match"
PEAK_PREDICTED = "predicted"


def peak_rows(
    matched, unmatched_pixels, unmatched_lines, a, b, sensor_max
) -> List[dict]:
    """Every peak in the sensor range, detected or predicted, sorted by pixel.

    Each row is {pixel, wavelength_nm, type, nist_intensity, delta_px}, where
    type is PEAK_DETECTED (matched to a NIST line), PEAK_NO_MATCH (detected,
    wavelength from the calibration) or PEAK_PREDICTED (NIST line expected
    inside the sensor but not detected). Fields that do not apply are NaN.
    """
    nan = float("nan")
    rows = [
        {
            "pixel": float(px),
            "wavelength_nm": float(info["wavelength_nm"]),
            "type": PEAK_DETECTED,
            "nist_intensity": float(info["intensity"]),
            "delta_px": float(info["delta_px"]),
        }
        for px, info in matched.items()
    ]
    rows += [
        {
            "pixel": float(px),
            "wavelength_nm": a * float(px) + b,
            "type": PEAK_NO_MATCH,
            "nist_intensity": nan,
            "delta_px": nan,
        }
        for px in unmatched_pixels
    ]
    for wl, intensity in unmatched_lines.items():
        pred_px = (wl - b) / a
        if 0 <= pred_px <= sensor_max:
            rows.append(
                {
                    "pixel": pred_px,
                    "wavelength_nm": float(wl),
                    "type": PEAK_PREDICTED,
                    "nist_intensity": float(intensity),
                    "delta_px": nan,
                }
            )
    rows.sort(key=lambda r: r["pixel"])
    return rows


def _rows_to_columns(rows: List[dict]) -> Dict[str, list]:
    keys = list(rows[0]) if rows else []
    return {k: [r[k] for r in rows] for k in keys}


def _export_tables(
    *,
    pkl_file,
    wavelengths_nm,
    peak_pixels,
    intensities,
    peaks,
    ref_pixels,
    ideal_pixels,
    sigma_px,
    window,
    sensor_range,
    x_raw,
    y_raw,
    popt,
    perr,
    a,
) -> Tuple[Dict[str, dict], Dict[str, str]]:
    """Collect the data drawn in plots A–F as {name: {description, columns}}.

    peak_i / peak_j are 0-based indices into the matched peaks sorted by
    wavelength. Pixel columns are the x-data of the uploaded figure. Columns named
    ``x_plot`` hold the x-axis greg actually draws in plots E and F: wavelength
    from the two-point seed calibration when reference pixels are set,
    otherwise pixel. A table that cannot be built is left out and its error is
    returned in the second dict, so one failure does not block the rest.
    """
    use_wl = ref_pixels is not None and len(ref_pixels) >= 2

    def x_plot(px):
        return _px_to_wl(px, ref_pixels) if use_wl else np.asarray(px, float)

    tables: Dict[str, dict] = {}
    errors: Dict[str, str] = {}

    def add(name, description, build):
        try:
            tables[name] = {"description": description, "columns": build()}
        except Exception as e:  # noqa: BLE001 - reported, not raised
            errors[name] = str(e)

    def sensor():
        x, y = max(_sensor_lines(pkl_file), key=lambda xy: xy[0].size)
        return {"pixel": x, "counts": y}

    def neighbours():
        table = dispersion_neighbours(wavelengths_nm, peak_pixels)[0].copy()
        table[:, :2] -= 1  # 1-based there; 0-based like the all-pairs table
        names = ["peak_i", "peak_j", "pixel_i", "pixel_j",
                 "wavelength_i_nm", "wavelength_j_nm", "scale_nm_per_px",
                 "pixel_mid"]
        return {n: table[:, k] for k, n in enumerate(names)}

    def linearity():
        order = np.argsort(np.asarray(peak_pixels, float))
        px = np.asarray(peak_pixels, float)[order]
        wl = np.asarray(wavelengths_nm, float)[order]
        fa, fb = np.polyfit(px, wl, 1)
        fit = fa * px + fb
        return {"pixel": px, "wavelength_nm": wl, "fit_nm": fit,
                "residual_nm": wl - fit}

    def all_pairs():
        table = dispersion_all_pairs(wavelengths_nm, peak_pixels)[0]
        names = ["peak_i", "peak_j", "pixel_i", "pixel_j",
                 "wavelength_i_nm", "wavelength_j_nm", "scale_nm_per_px",
                 "pixel_mid", "distance_px"]
        return {n: table[:, k] for k, n in enumerate(names)}

    def measured_normalised():
        lines = _sensor_lines(pkl_file)
        normed, _ = _normalise_arrays([y for _, y in lines])
        cols = {"line": [], "pixel": [], "x_plot": [], "intensity_norm": []}
        for k, ((x, _), y) in enumerate(zip(lines, normed)):
            cols["line"] += [k] * x.size
            cols["pixel"] += x.tolist()
            cols["x_plot"] += x_plot(x).tolist()
            cols["intensity_norm"] += y.tolist()
        return cols

    def nist_ideal():
        cols = {"peak": [], "ideal_pixel": [], "pixel": [], "x_plot": [],
                "intensity_norm": []}
        gaussians = _ideal_gaussians(
            ideal_pixels, intensities, sigma_px, window, sensor_range
        )
        for k, (x0, _, xs_px, ys) in enumerate(gaussians):
            cols["peak"] += [k] * xs_px.size
            cols["ideal_pixel"] += [x0] * xs_px.size
            cols["pixel"] += xs_px.tolist()
            cols["x_plot"] += x_plot(xs_px).tolist()
            cols["intensity_norm"] += ys.tolist()
        return cols

    def gauss_curve():
        return {"pixel": x_raw, "x_plot": x_plot(x_raw), "counts": y_raw,
                "fit_counts": _gaussian_model(x_raw, *popt)}

    def gauss_peaks():
        p = np.asarray(popt, float)[:-1].reshape(-1, 3)
        e = np.asarray(perr, float)[:-1].reshape(-1, 3)
        sigma = np.abs(p[:, 2])
        return {"peak": np.arange(len(p)), "amplitude": p[:, 0],
                "center_px": p[:, 1], "sigma_px": sigma,
                "sigma_px_err": e[:, 2], "sigma_nm": sigma * abs(a),
                "sigma_nm_err": e[:, 2] * abs(a),
                "offset": [float(popt[-1])] * len(p)}

    add("sensor_population",
        "Raw trace from the uploaded figure (its longest line).", sensor)
    add("peaks",
        "All peaks in the sensor range: detected and matched, detected with "
        "no NIST match, and NIST lines predicted but not found (the table "
        "above the plots).", lambda: _rows_to_columns(peaks))
    add("A_neighbour_scales",
        "Plot A: nm/px between neighbouring matched peaks (sorted by "
        "wavelength), drawn at pixel_mid over the sensor trace.", neighbours)
    add("B_linearity",
        "Plot B: matched peaks, linear fit of wavelength vs pixel and the "
        "residuals.", linearity)
    add("C_D_all_pairs",
        "Plots C and D: nm/px for every pair of matched peaks. C draws "
        "scale_nm_per_px vs pixel_mid coloured by peak_i; D draws it vs "
        "distance_px. peak_i/peak_j index the matched peaks sorted by "
        "wavelength, from 0.", all_pairs)
    add("E_measured_normalised",
        "Plot E: measured trace(s), median-subtracted and normalised to the "
        "joint max.", measured_normalised)
    add("E_nist_ideal",
        "Plot E: idealised NIST Gaussians, amplitude proportional to the "
        "NIST intensity.", nist_ideal)
    if popt is not None and len(popt):
        add("F_gaussian_fit",
            "Plot F: raw trace and the multi-Gaussian fit.", gauss_curve)
        add("F_gaussian_peaks",
            "Plot F: fitted parameters per peak; counts = sum of amplitude * "
            "exp(-(x-center)^2 / 2 sigma^2) + offset. *_err columns are 1-sigma "
            "fit uncertainties. Below about 0.5 px sigma depends on where the "
            "line falls within its pixel, so it is not the optical width.",
            gauss_peaks)
    return tables, errors


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────
def run_neon_analysis(
    pkl_file,
    detected_pixels: List[float],
    ref_wavelengths_nm: List[float],
    ref_pixels: List[float],
    reference_spectrum: Optional[Dict[float, float]] = None,
    tolerance_px: float = 5.0,
    ideal_pixels: Optional[List[float]] = None,
    scale_ylim=None,
    window: int = 12,
    ideal_color: Optional[str] = None,
    full_sensor: bool = False,
) -> dict:
    """Run the full Neon calibration pipeline and produce all six analysis figures.

    Parameters
    ----------
    pkl_file           : file path (str) or BytesIO — pickled sensor-population figure
    detected_pixels    : pixel positions of every visible peak
    ref_wavelengths_nm : two known Neon wavelengths (seed calibration)
    ref_pixels         : pixel positions of those two wavelengths (same order)
    reference_spectrum : {wavelength_nm: intensity}; defaults to NEON_REFERENCE_SPECTRUM
    tolerance_px       : max pixel residual to match a peak to a Neon line
    ideal_pixels       : override auto-computed ideal pixel positions
    scale_ylim         : (ymin, ymax) for the scale axis in plots A / B / C
    window             : half-width in pixels of each ideal Gaussian patch (plot D)
    ideal_color        : hex colour for ideal spectrum lines (plot D)
    full_sensor        : True → sensor range 0–511 px, False → 0–255 px

    Returns
    -------
    dict with keys
        matched          : {pixel: {wavelength_nm, intensity, pred_pixel, delta_px}}
        unmatched_pixels : list of unmatched detected pixels
        unmatched_lines  : {wavelength_nm: intensity} for unmatched Neon lines
        calibration      : {a_nm_per_pixel, b_nm}
        ideal_pixels_used: list
        gauss_fit        : {sigmas_px, popt, perr}
        figs             : {A, B, C, D, E, F}  — matplotlib Figure objects
        stats            : {mean_scale_neighbours, mean_scale_all_pairs,
                            a_nm_per_pixel, b_nm}
        peaks            : peak_rows() — every peak in the sensor range
        tables           : {name: {description, columns}} — data behind the plots
        export_errors    : {name: message} for tables that could not be built
    """
    if reference_spectrum is None:
        reference_spectrum = NEON_REFERENCE_SPECTRUM
    sensor_range = (0, 511) if full_sensor else (0, 255)

    # ── 1. Match peaks to Neon lines ─────────────────────────────────────────
    matched, unmatched_pixels, unmatched_lines, a, b = match_peaks_to_neon(
        detected_pixels=detected_pixels,
        ref_wavelengths_nm=ref_wavelengths_nm,
        ref_pixels=ref_pixels,
        reference_spectrum=reference_spectrum,
        tolerance_px=tolerance_px,
    )

    wavelengths_nm = [v["wavelength_nm"] for v in matched.values()]
    peak_pixels = list(matched.keys())
    intensities = [v["intensity"] for v in matched.values()]

    if len(peak_pixels) == 0:
        raise ValueError(
            "No peaks matched any Neon line. "
            "Check detected_pixels / ref_pixels or increase tolerance_px."
        )
    if len(peak_pixels) < 2:
        raise ValueError(
            f"Only {len(peak_pixels)} peak matched — at least 2 are needed "
            "for scale analysis."
        )

    # ── 2. Compute ideal pixel positions ─────────────────────────────────────
    if ideal_pixels is None:
        ideal_pixels = _ideal_pixels(
            wavelengths_nm,
            peak_pixels,
            mean_scale=dispersion_neighbours(wavelengths_nm, peak_pixels)[-1],
        )

    # ── 3. Fit Gaussians to the raw sensor data ───────────────────────────────
    _gauss_ok = False
    x_raw = y_raw = popt = perr = None
    sigmas_px = np.full(len(peak_pixels), float("nan"))
    _gauss_fit: dict = {"sigmas_px": sigmas_px.tolist(), "popt": [], "perr": []}
    _gauss_error: Optional[str] = None
    try:
        raw_fig = _load_pickle_fig(pkl_file)
        raw_ax = max(
            raw_fig.axes,
            key=lambda ax: sum(
                len(ln.get_xdata())
                for ln in ax.lines
                if ln.get_xdata() is not None
            ),
        )
        ln = max(
            raw_ax.lines,
            key=lambda l: 0 if l.get_xdata() is None else len(l.get_xdata()),
        )
        x_raw = np.asarray(ln.get_xdata(), float)
        y_raw = np.asarray(ln.get_ydata(), float)
        plt.close(raw_fig)
        sigmas_px, popt, perr = fit_gaussians(x_raw, y_raw, peak_pixels)
        _gauss_fit = {
            "sigmas_px": sigmas_px.tolist(),
            "popt": popt.tolist(),
            "perr": perr.tolist(),
        }
        _gauss_ok = True
    except Exception as _e:
        _gauss_error = str(_e)

    # ── 4. Six plots — each isolated so one failure does not block the rest ───
    _, _, _, _mean_scale = dispersion_neighbours(wavelengths_nm, peak_pixels)
    sigma_px = _mean_scale / 3.0

    figs: dict = {}
    plot_errors: dict = {}
    _data_A: dict = {"mean_scale_neighbours": float("nan")}
    _data_B: dict = {"mean_scale_all_pairs": float("nan")}
    _data_E: dict = {"a_nm_per_pixel": a, "b_nm": b}

    try:
        _fig, _d = plot_neighbour_scales(
            pkl_file,
            wavelengths_nm,
            peak_pixels,
            scale_ylim=scale_ylim,
            ref_pixels=ref_pixels,
        )
        figs["A"] = _fig
        _data_A = _d
    except Exception as _e:
        figs["A"] = None
        plot_errors["A"] = str(_e)

    try:
        _fig, _d = plot_linearity(
            pixels=peak_pixels, wavelengths_nm=wavelengths_nm
        )
        figs["B"] = _fig
        _data_E = _d
    except Exception as _e:
        figs["B"] = None
        plot_errors["B"] = str(_e)

    try:
        _fig, _d = plot_allpair_scales(
            wavelengths_nm,
            peak_pixels,
            scale_ylim=scale_ylim,
        )
        figs["C"] = _fig
        _data_B = _d
    except Exception as _e:
        figs["C"] = None
        plot_errors["C"] = str(_e)

    try:
        _fig, _ = plot_scale_vs_separation(
            wavelengths_nm,
            peak_pixels,
            scale_ylim=scale_ylim,
        )
        figs["D"] = _fig
    except Exception as _e:
        figs["D"] = None
        plot_errors["D"] = str(_e)

    try:
        figs["E"] = plot_ideal_spectrum(
            pkl_file,
            ideal_pixels=ideal_pixels,
            intensities=intensities,
            sigma_px=sigma_px,
            window=window,
            ideal_color=ideal_color,
            sensor_range=sensor_range,
            ref_pixels=ref_pixels,
        )
    except Exception as _e:
        figs["E"] = None
        plot_errors["E"] = str(_e)

    if _gauss_ok:
        try:
            figs["F"] = plot_gaussian_fit(
                x_raw,
                y_raw,
                popt,
                scale_nm_per_px=a,
                ref_pixels=ref_pixels,
            )
        except Exception as _e:
            figs["F"] = None
            plot_errors["F"] = str(_e)
    else:
        figs["F"] = None
        plot_errors["F"] = _gauss_error or "Gaussian fit failed"

    # ── 5. The numbers behind the plots, for export ──────────────────────────
    peaks = peak_rows(
        matched, unmatched_pixels, unmatched_lines, a, b, sensor_range[1]
    )
    tables, export_errors = _export_tables(
        pkl_file=pkl_file,
        wavelengths_nm=wavelengths_nm,
        peak_pixels=peak_pixels,
        intensities=intensities,
        peaks=peaks,
        ref_pixels=ref_pixels,
        ideal_pixels=ideal_pixels,
        sigma_px=sigma_px,
        window=window,
        sensor_range=sensor_range,
        x_raw=x_raw,
        y_raw=y_raw,
        popt=popt if _gauss_ok else None,
        perr=perr if _gauss_ok else None,
        a=a,
    )

    return {
        "peaks": peaks,
        "tables": tables,
        "export_errors": export_errors,
        "matched": matched,
        "unmatched_pixels": unmatched_pixels,
        "unmatched_lines": unmatched_lines,
        "calibration": {"a_nm_per_pixel": a, "b_nm": b},
        "ideal_pixels_used": ideal_pixels,
        "gauss_fit": _gauss_fit,
        "figs": figs,
        "plot_errors": plot_errors,
        "stats": {
            "mean_scale_neighbours": _data_A["mean_scale_neighbours"],
            "mean_scale_all_pairs": _data_B["mean_scale_all_pairs"],
            "a_nm_per_pixel": _data_E["a_nm_per_pixel"],
            "b_nm": _data_E["b_nm"],
        },
    }
