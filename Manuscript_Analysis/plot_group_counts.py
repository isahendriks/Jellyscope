#%%
"""
Predicted groups over time, from kept_crops.csv (apply_debris_filter.py):
  1. number of crops per group per time bin
  2. the same per litre: divided by the volume sampled in that bin = frames x imaged volume x the part of the window
     that is not flat (blind) or covered by debris (frames per hour from hourly_debris.csv, flat / covered share from
     full_frame_coverage.csv, both from window_coverage.py)
  3. an interactive version (HTML, plotly): zoom, hover a bar for count / volume / per litre, legend to hide groups
Only to illustrate the progress: these are raw crop counts, so one organism seen in several frames counts several times.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PROJECT = r"C:\Users\IsaH\Documents\Jellyscope_manuscript\Kristineberg_260818_260915"
RUN_FOLDER = os.path.join(PROJECT, "Debris_filter_ft2h2")
VOLUME_FILE = os.path.join(PROJECT, "window_coverage", "hourly_debris.csv")           # frames per hour (window_coverage.py)
FULL_FRAME_FILE = os.path.join(PROJECT, "window_coverage", "full_frame_coverage.csv")  # flat + covered share per full frame
FRAME_VOLUME_L = 91 * 91 * 71 / 1e6  # imaged volume per frame [L]: field of view 91 x 91 mm x depth of field 71 mm
BIN_HOURS = 4                     # bin size in hours (whole hours: the sampled volume is known per hour), e.g. 1, 6, 24, 168
BIN = f"{BIN_HOURS}h"
BIN_LABEL = f"{BIN_HOURS} h"
X_START, X_END = pd.Timestamp("2026-08-18"), pd.Timestamp("2026-09-15")   # x axis of the plots
LEAVE_OUT = ["Debris"]            # groups not plotted
MIN_CONFIDENCE = 0.5               # crops the classifier is less sure of are not counted (0 = count all). The confidence is
                                   # species_confidence in kept_crops.csv: p(group), times p(species | group) if a species is named
MIN_VOLUME_L = 10                  # bins with less sampled volume get no concentration (too noisy / not sampled)
SHADE_NIGHT = True                 # grey between sunset and sunrise
LAT, LON = 58.25, 11.45            # Kristineberg
UTC_OFFSET_H = 2                   # the frame times in the file names are local summer time (CEST = UTC + 2)

def sun_times(day):
    """Sunrise and sunset (local time) on a day, with the NOAA solar position equations (accurate to ~1 min)."""
    g = 2 * np.pi / 365 * (day.dayofyear - 1)
    eqtime = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g) - 0.040849 * np.sin(2 * g))
    decl = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g) + 0.000907 * np.sin(2 * g)
            - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    lat = np.radians(LAT)
    hour_angle = np.degrees(np.arccos(np.cos(np.radians(90.833)) / (np.cos(lat) * np.cos(decl)) - np.tan(lat) * np.tan(decl)))
    to_local = lambda utc_minutes: day.normalize() + pd.Timedelta(minutes=utc_minutes + 60 * UTC_OFFSET_H)
    return to_local(720 - 4 * (LON + hour_angle) - eqtime), to_local(720 - 4 * (LON - hour_angle) - eqtime)

def shade_nights(ax):
    for day in pd.date_range(X_START - pd.Timedelta(days=1), X_END):
        _, sunset = sun_times(day)
        sunrise, _ = sun_times(day + pd.Timedelta(days=1))
        ax.axvspan(sunset, sunrise, color="grey", alpha=0.15, linewidth=0, zorder=0)

#%% Counts and sampled volume per bin

kept = pd.read_csv(os.path.join(RUN_FOLDER, "kept_crops.csv"))
kept = kept[~kept["group"].isin(LEAVE_OUT)]
### 'unclear' crops (group margin below the model's unclear margin, train_heads.py models) are not counted
if "unclear" in kept.columns:
    print(f"Unclear: {int(kept['unclear'].sum()):,} of {len(kept):,} crops left out")
    kept = kept[~kept["unclear"].astype(bool)]
confident = kept["species_confidence"] >= MIN_CONFIDENCE
print(f"MIN_CONFIDENCE {MIN_CONFIDENCE}: {confident.sum():,} of {len(kept):,} crops counted ({confident.mean():.1%})")
print(kept.assign(counted=confident).groupby("group")["counted"].agg(["size", "mean"])
      .rename(columns={"size": "crops", "mean": "part counted"}).round(3).to_string())
kept = kept[confident]
### Novel crops (novelty_detection.py) are counted, only reported here
novelty_file = os.path.join(RUN_FOLDER, "novelty.csv")
if os.path.exists(novelty_file):
    novel = kept["filepath"].map(pd.read_csv(novelty_file, usecols=["filepath", "novel"]).set_index("filepath")["novel"])
    print(f"Of the counted crops {int(novel.sum()):,} ({novel.mean():.1%}) are flagged novel (still counted); per group:")
    print(novel.groupby(kept["group"]).mean().round(3).sort_values(ascending=False).to_string())
### Time of the frame, from the file name: frame_<YYYYMMDD>_<HHMMSS>_...
stamp = kept["filepath"].map(os.path.basename).str.extract(r"frame_(\d{8})_(\d{6})")
kept["time"] = pd.to_datetime(stamp[0] + stamp[1], format="%Y%m%d%H%M%S")
### origin="epoch": crops and volume get the same bin edges (24 h bins start at midnight)
counts = kept.groupby([pd.Grouper(key="time", freq=BIN, origin="epoch"), "group"]).size().unstack(fill_value=0)
counts = counts[counts.sum().sort_values(ascending=False).index]          # biggest groups first

### Sampled volume per hour = frames x imaged volume x the free part of the window. The free part (not flat / blind and
### not covered by debris) is known from the full frames (one per 30 min), interpolated to the middle of each hour
hourly = pd.read_csv(VOLUME_FILE, parse_dates=["hour"])
full = pd.read_csv(FULL_FRAME_FILE, parse_dates=["time"]).sort_values("time")
free = (1 - (full["flat_percent"] + full["covered_percent_of_frame"]) / 100).clip(0, 1)
middle = hourly["hour"] + pd.Timedelta(minutes=30)
hourly["free_part"] = np.interp(middle.astype("int64"), full["time"].astype("int64"), free)
hourly["sampled_volume_L"] = hourly["frames"] * FRAME_VOLUME_L * hourly["free_part"]
print(f"Imaged volume {FRAME_VOLUME_L:.3f} L per frame; free part of the window: median {hourly['free_part'].median():.2f}, "
      f"min {hourly['free_part'].min():.2f}; sampled {hourly['sampled_volume_L'].median():.0f} L per hour (median)")
volume = hourly.set_index("hour")["sampled_volume_L"].resample(BIN, origin="epoch").sum()
volume = volume.reindex(counts.index).fillna(0)
per_litre = counts.div(volume.where(volume >= MIN_VOLUME_L), axis=0)      # NaN where (almost) nothing was sampled
print(f"Bin {BIN_LABEL}: {len(counts)} bins, sampled volume {volume.sum():,.0f} L in total; "
      f"{(volume < MIN_VOLUME_L).sum()} bins with < {MIN_VOLUME_L} L (no concentration)")
print(pd.DataFrame({"crops": counts.sum(), "per L (mean over bins)": per_litre.mean()}).round(3).to_string())

#%% Plot: counts per litre, one panel per group

bar_width = pd.Timedelta(BIN) * 0.8
n_cols = 2
n_rows = -(-len(per_litre.columns) // n_cols)
fig, axes = plt.subplots(n_rows, n_cols, figsize=(13, 1.8 * n_rows), sharex=True, squeeze=False)
for ax, name in zip(axes.flat, per_litre.columns):
    ax.bar(per_litre.index, per_litre[name], width=bar_width, align="edge", color="seagreen")
    ax.set_title(f"{name}  (mean {per_litre[name].mean():.3f} per L)", fontsize=9, loc="left")
    ax.grid(axis="y", alpha=0.3)
    if SHADE_NIGHT:
        shade_nights(ax)
for ax in list(axes.flat)[len(per_litre.columns):]:
    ax.set_visible(False)
axes[0, 0].set_xlim(X_START, X_END)
fig.suptitle(f"Counts per liter (bins of {BIN_LABEL}, confidence >= {MIN_CONFIDENCE}, {os.path.basename(RUN_FOLDER)})")
fig.autofmt_xdate()
fig.tight_layout()
fig.savefig(os.path.join(RUN_FOLDER, f"counts_per_liter_{BIN_HOURS}h_conf{MIN_CONFIDENCE}.png"), dpi=200)
plt.show()

#%% Plot the sampled volume per bin (to check the correction)

fig, ax = plt.subplots(figsize=(13, 2.5))
ax.bar(volume.index, volume, width=bar_width, align="edge", color="grey")
ax.axhline(MIN_VOLUME_L, color="red", linestyle=":", label=f"MIN_VOLUME_L = {MIN_VOLUME_L}")
ax.set_ylabel(f"litres per {BIN_LABEL}")
ax.set_title("Sampled volume (window_coverage.py)")
if SHADE_NIGHT:
    shade_nights(ax)
ax.set_xlim(X_START, X_END)
ax.legend()
fig.autofmt_xdate()
fig.tight_layout()
plt.show()

#%% Interactive plot (HTML): one panel per group + the sampled volume, shared time axis

import plotly.graph_objects as go
from plotly.subplots import make_subplots

groups = list(per_litre.columns)
fig = make_subplots(rows=len(groups) + 1, cols=1, shared_xaxes=True, vertical_spacing=0.012,
                    subplot_titles=[f"{g}  (mean {per_litre[g].mean():.3f} per L, {counts[g].sum():,} crops)" for g in groups]
                                   + [f"sampled volume (L per {BIN_LABEL})"])
palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22",
           "#17becf", "#393b79", "#ad494a", "#637939", "#7b4173"]
centres = per_litre.index + pd.Timedelta(BIN) / 2
hover = ("%{x|%d %b %H:%M}<br>%{customdata[0]} crops in %{customdata[1]:.0f} L"
         "<br><b>%{customdata[2]:.3f} per L</b><extra>%{fullData.name}</extra>")
for i, g in enumerate(groups):
    fig.add_trace(go.Bar(x=centres, y=per_litre[g], name=g, marker_color=palette[i % len(palette)],
                         customdata=np.column_stack([counts[g], volume, per_litre[g]]), hovertemplate=hover),
                  row=i + 1, col=1)
fig.add_trace(go.Bar(x=centres, y=volume, name="sampled volume", marker_color="grey",
                     hovertemplate="%{x|%d %b %H:%M}<br>%{y:.0f} L<extra></extra>"), row=len(groups) + 1, col=1)
fig.add_hline(y=MIN_VOLUME_L, line_dash="dot", line_color="red", row=len(groups) + 1, col=1)
if SHADE_NIGHT:
    for day in pd.date_range(X_START - pd.Timedelta(days=1), X_END):
        _, sunset = sun_times(day)
        sunrise, _ = sun_times(day + pd.Timedelta(days=1))
        fig.add_vrect(x0=sunset, x1=sunrise, fillcolor="grey", opacity=0.12, line_width=0, layer="below", row="all", col=1)
### Buttons: per litre or raw counts (the volume panel stays)
n = len(groups)
fig.update_layout(
    updatemenus=[dict(type="buttons", direction="right", x=0, y=1.0, xanchor="left", yanchor="bottom", buttons=[
        dict(label="per litre", method="restyle", args=[{"y": [per_litre[g] for g in groups]}, list(range(n))]),
        dict(label="crops", method="restyle", args=[{"y": [counts[g] for g in groups]}, list(range(n))])])],
    title=dict(text=f"Counts per litre, bins of {BIN_LABEL}, confidence >= {MIN_CONFIDENCE}, unclear left out "
                    f"({os.path.basename(RUN_FOLDER)})", y=0.995),
    height=170 * (n + 1), bargap=0.15, showlegend=False, margin=dict(l=60, r=20, t=90, b=40), template="plotly_white")
fig.update_xaxes(range=[X_START, X_END], showticklabels=True, tickformat="%d %b")
fig.update_annotations(font_size=12, x=0, xanchor="left")
out = os.path.join(RUN_FOLDER, f"counts_per_liter_{BIN_HOURS}h_conf{MIN_CONFIDENCE}.html")
fig.write_html(out, include_plotlyjs=True)
print(f"Saved {out}: open it in a browser (drag to zoom, double-click to reset; all panels share the time axis)")
# %%
