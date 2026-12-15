"""Generate benchmark plots from retained numerical data; no manuscript is needed."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.machinery
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
DATA = HERE / "plot_data.json"
EXPECTED_DATA_SHA256 = "44772227b3609f8ef4ccbbdd423df7cbfae78e0b9dfd968e0b3aa07e08bb5ea4"
BLUE, ORANGE = "#0072B2", "#D55E00"
OUT = REPO / "outputs" / "figures"
FIGURES = {}
TYPOGRAPHY = {}
LABELS = {}


def bind(path):
    return {"path": path.relative_to(OUT).as_posix(), "sha256": sha(path)}


def validate_data(data):
    """Check current series identities and intervals without changing their signs."""
    expected = {"ks": (504, 504), "cb": (250, 250)}
    for problem, (evaluated, planned) in expected.items():
        rows = data["primary"][problem]
        assert sum(row["count"] for row in rows) == evaluated
        assert sum(row["planned"] for row in rows) == planned
        for row in rows:
            intervals = row["numerical_objective_gap_intervals"]
            assert len(intervals) == row["count"]
            assert all(math.isfinite(lo) and math.isfinite(hi) and lo <= hi for lo, hi in intervals)
            middle = [(lo + hi) / 2 for lo, hi in intervals]
            assert math.isclose(statistics.mean(middle), row["mean_objective_gap_pct"], abs_tol=1e-12)
            assert math.isclose(statistics.median(middle), row["median_objective_gap_pct"], abs_tol=1e-12)
    ks_intervals = [interval for row in data["primary"]["ks"] for interval in row["numerical_objective_gap_intervals"]]
    benchmark = data["KS_benchmark"]
    assert sorted(lo for lo, hi in ks_intervals) == benchmark["objective_gap_lower_pct_sorted"]
    assert sorted(hi for lo, hi in ks_intervals) == benchmark["objective_gap_upper_pct_sorted"]
    assert benchmark["empirical_fraction"] == [(i + 1) / 504 for i in range(504)]
    assert list(map(int, benchmark["item_sizes"])) == [row["size"] for row in data["primary"]["ks"]]
    assert len(benchmark["method_mean_seconds"]) == len(benchmark["Neur2RO_reported_mean_seconds"]) == 7
    provenance = json.loads((HERE / "PROVENANCE.json").read_text(encoding="utf-8"))
    cb_checks = {}
    for key in ("primary",):
        digest = hashlib.sha256(json.dumps(data[key]["cb"], sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        assert digest == provenance["unchanged_CB_series_sha256"][key]
        cb_checks[key] = digest
    return {
        "counts": {problem: {"evaluated": count, "planned": planned} for problem, (count, planned) in expected.items()},
        "primary_means_and_medians_match_interval_midpoints": True,
        "KS_cdf_matches_504_terminal_incumbent_intervals": True,
        "native_primary_acceptance_retained": provenance["coverage"]["primary_native_accepted"],
        "unchanged_CB_series_sha256": cb_checks,
        "gain_to_gap_transform_applied": False,
        "series_sha256": {
            key: hashlib.sha256(json.dumps(data[key], sort_keys=True, separators=(",", ":")).encode()).hexdigest()
            for key in ("primary", "KS_benchmark")
        },
    }


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fallback_fonts():
    import fontTools.misc
    used = []
    try:
        import fontTools.misc.bezierTools
    except ImportError:
        for name, path in [
            ('fontTools.misc.bezierTools', Path(fontTools.misc.__file__).parent / 'bezierTools.py'),
            ('fontTools.varLib.iup', Path(fontTools.misc.__file__).parent.parent / 'varLib/iup.py'),
        ]:
            loader = importlib.machinery.SourceFileLoader(name, str(path))
            spec = importlib.util.spec_from_loader(name, loader)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            loader.exec_module(module)
            used.append(name)
    return used


def clean_axes(ax):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis='y', color='0.91', lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(length=3, width=0.65)


def save(fig, name, plt, matplotlib):
    pdf, png = OUT / (name + '.pdf'), OUT / (name + '.png')
    fig.savefig(pdf, metadata={'Creator': 'Objective-gap figure transformation from retained data', 'CreationDate': None, 'ModDate': None})
    fig.savefig(png, dpi=240)
    texts = [item for item in fig.findobj(matplotlib.text.Text) if item.get_text().strip()]
    assert all('reward' not in item.get_text().lower() for item in texts)
    minimum, maximum = min(item.get_fontsize() for item in texts), max(item.get_fontsize() for item in texts)
    assert minimum >= 8.5 and maximum <= 10
    assert abs(fig.get_figwidth() - 5.1) < 1e-12
    scale = (372 / 72.27) / 5.1
    TYPOGRAPHY[name] = {'PDF_width_inches': 5.1, 'PDF_height_inches': fig.get_figheight(),
                        'minimum_source_font_pt': minimum, 'maximum_source_font_pt': maximum,
                        'minimum_final_font_pt': minimum * scale, 'maximum_final_font_pt': maximum * scale}
    LABELS[name] = sorted(set(item.get_text() for item in texts))
    FIGURES[name] = {'pdf': bind(pdf), 'png': bind(png)}
    plt.close(fig)


def primary_figure(data, plt, matplotlib):
    fig, axes = plt.subplots(1, 2, figsize=(5.1, 2.85))
    for ax, key, letter, xlabel in zip(axes, ['ks', 'cb'], ['(a)', '(b)'], ['Items', 'Projects']):
        group = data['primary'][key]
        sizes = [r['size'] for r in group]
        ax.axhline(0, color='0.3', lw=0.75)
        ax.plot(sizes, [r['mean_objective_gap_pct'] for r in group], color=BLUE, marker='o', markersize=4.3, lw=1.15, label='Mean')
        ax.plot(sizes, [r['median_objective_gap_pct'] for r in group], color=ORANGE, marker='s', markerfacecolor='white', markersize=4.3, lw=1.05, ls='--', label='Median')
        ax.set(xticks=sizes, xlabel=xlabel, ylabel='Relative objective gap (%)')
        ax.text(-0.17, 1.04, letter, transform=ax.transAxes, fontsize=10)
        ax.text(0.98, 0.97 if key == 'ks' else 0.03, '504/504 evaluated' if key == 'ks' else '250/250 evaluated',
                ha='right', va='top' if key == 'ks' else 'bottom', transform=ax.transAxes, fontsize=8.5, color='0.25')
        clean_axes(ax)
    axes[0].set(ylim=(-0.4, 0.82), yticks=[-0.4, -0.2, 0, 0.2, 0.4, 0.6, 0.8])
    axes[1].set(ylim=(-2.75, 0.12), yticks=[-2.5, -2, -1.5, -1, -0.5, 0])
    axes[0].legend(frameon=False, loc='upper right', bbox_to_anchor=(1, 0.88))
    fig.tight_layout(w_pad=1.7, pad=0.6)
    save(fig, 'Fig2_ObjectiveGapBySize', plt, matplotlib)


def benchmark_figure(data, plt, matplotlib):
    import numpy as np
    d = data['KS_benchmark']
    fig, axes = plt.subplots(1, 2, figsize=(5.1, 2.8))
    positions, width = np.arange(len(d['item_sizes'])), 0.37
    axes[0].bar(positions - width / 2, d['method_mean_seconds'], width, color=BLUE, label='LG-CCG')
    axes[0].bar(positions + width / 2, d['Neur2RO_reported_mean_seconds'], width, color=ORANGE, label='Neur2RO', hatch='//', linewidth=0)
    axes[0].set(xticks=positions, xticklabels=d['item_sizes'], xlabel='Items', ylabel='Mean algorithm time (s)')
    axes[0].legend(frameon=False, loc='upper left')
    axes[1].step(d['objective_gap_lower_pct_sorted'], d['empirical_fraction'], where='post', color=BLUE, lw=1.3)
    axes[1].step(d['objective_gap_upper_pct_sorted'], d['empirical_fraction'], where='post', color=BLUE, lw=1.3, ls='--')
    axes[1].axvline(0, color='0.5', lw=0.7)
    axes[1].axvline(1, color='0.55', lw=0.7, ls=':')
    axes[1].set(xlim=(-10, 20), ylim=(0, 1.03), xlabel='Relative objective gap (%)', ylabel='Fraction of 504 pairs')
    maximum = d['objective_gap_upper_pct_sorted'][-1]
    assert -10 < d['objective_gap_lower_pct_sorted'][0] and maximum < 20
    axes[1].annotate('Largest gap:\n18.98%', xy=(maximum, 1), xytext=(4.5, 0.66),
                     arrowprops=dict(arrowstyle='-', color='0.4', lw=0.7), fontsize=8.5)
    for ax, letter in zip(axes, ['(a)', '(b)']):
        ax.set_title(letter, loc='left', fontsize=10)
        clean_axes(ax)
    fig.tight_layout(w_pad=1.4, pad=0.5)
    save(fig, 'Fig3_KnapsackBenchmark', plt, matplotlib)


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=OUT,
        help="new output directory (default: outputs/figures); existing directories are refused",
    )
    args = parser.parse_args()
    OUT = args.output_dir.resolve()
    if OUT.exists():
        parser.error("Output directory already exists; choose a fresh directory with --output-dir.")
    if sha(DATA) != EXPECTED_DATA_SHA256:
        parser.error("plot_data.json differs from the retained, already-transformed objective-gap data.")
    data = json.loads(DATA.read_text(encoding="utf-8"))
    checks = validate_data(data)
    # Keep Matplotlib's generated cache in the output tree as well.
    OUT.mkdir(parents=True, exist_ok=False)
    os.environ["MPLCONFIGDIR"] = str(OUT / "matplotlib")
    try:
        fallback = fallback_fonts()
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy
    except ImportError as error:
        parser.error("Use a Python environment with Matplotlib, NumPy and fontTools installed: " + str(error))
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 10,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
        "pdf.fonttype": 42, "ps.fonttype": 42, "axes.linewidth": 0.65,
    })
    primary_figure(data, plt, matplotlib)
    benchmark_figure(data, plt, matplotlib)
    receipt = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "input": {"path": "analysis/figures/plot_data.json", "sha256": sha(DATA)},
        "generator_sha256": sha(Path(__file__)),
        "data_provenance_sha256": sha(HERE / "PROVENANCE.json"),
        "python_version": sys.version.split()[0],
        "matplotlib_version": matplotlib.__version__,
        "numpy_version": numpy.__version__,
        "series_checks": checks,
        "outputs": FIGURES,
        "per_figure_typography": TYPOGRAPHY,
        "plotted_text": LABELS,
        "bundled_pure_python_fonttools_fallback": fallback,
        "optimizer_calls": 0,
        "objective_evaluations": 0,
        "bootstrap_runs": 0,
    }
    target = OUT / "FIGURE_GENERATION_RECEIPT.json"
    target.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    for name in FIGURES:
        print("Generated " + str(OUT / (name + ".pdf")))
    print("Verified retained series and recorded labels; receipt: " + str(target))


if __name__ == "__main__":
    main()
