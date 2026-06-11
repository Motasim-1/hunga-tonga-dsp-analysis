import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# -------- CONFIG --------
FILTER_KEY = "y2"  # 'y1', 'y2' or 'y3'
TMAX_SEC = None  # e.g., 48*3600 for 48 hours, or None for full series
GD_SAMPLES = None  # e.g., (L-1)//2 to compensate FIR group delay

# Hunga Tonga coordinates (approx.)
HUNGA_LAT, HUNGA_LON = -20.546, -175.390


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance (km) between (lat1, lon1) and (lat2, lon2)."""
    R = 6371.0
    lat1, lon1 = np.radians(lat1), np.radians(lon1)
    lat2, lon2 = np.radians(lat2), np.radians(lon2)
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return R * 2 * np.arcsin(np.sqrt(a))


def main():
    # --- Load data ---
    npz_path = Path("filtered_outputs.npz")
    if not npz_path.exists():
        raise FileNotFoundError(f"File not found: {npz_path.resolve()}")

    Z = np.load(npz_path, allow_pickle=True)
    required = {"data", "lats", "lons", "dt", FILTER_KEY}
    missing = required - set(Z.files)
    if missing:
        raise KeyError(f"Missing keys in NPZ: {sorted(missing)}. Available: {Z.files}")

    Y = np.asarray(Z[FILTER_KEY])  # (N_sta, N_samples)
    lats = np.asarray(Z["lats"], float).ravel()
    lons = np.asarray(Z["lons"], float).ravel()
    dt = np.asarray(Z["dt"], float)

    N_sta, N_samp = Y.shape

    # Handle dt (scalar or vector)
    if dt.size == 1:
        dt_vec = np.full(N_sta, float(dt))
    elif dt.size == N_sta:
        dt_vec = dt
    else:
        raise ValueError(f"dt shape {dt.shape}, expected scalar or ({N_sta},).")

    # Optional group delay compensation
    if GD_SAMPLES is not None and 0 < GD_SAMPLES < N_samp:
        Y = np.hstack([Y[:, GD_SAMPLES:], np.tile(Y[:, [-1]], (1, GD_SAMPLES))])

    # Normalize and trim time series
    T_hours_list, Y_proc = [], []
    t_hours_max = 0.0
    for i in range(N_sta):
        ti = np.arange(Y.shape[1]) * dt_vec[i]
        yi = Y[i]

        if TMAX_SEC is not None:
            m = ti <= TMAX_SEC
            ti, yi = ti[m], yi[m]

        denom = np.nanmax(np.abs(yi)) if yi.size else 1.0
        yi = yi / (denom if denom != 0 else 1.0)

        T_hours_list.append(ti / 3600.0)
        Y_proc.append(yi)
        if ti.size:
            t_hours_max = max(t_hours_max, ti[-1] / 3600.0)

    # Distances and sorting
    dists_km = haversine_km(HUNGA_LAT, HUNGA_LON, lats, lons)
    order = np.argsort(dists_km)
    d_sorted = dists_km[order]
    T_sorted = [T_hours_list[i] for i in order]
    Y_sorted = [Y_proc[i] for i in order]

    # Common time grid (hours)
    dt_min = float(np.min(dt_vec))
    t_common = np.arange(0.0, (t_hours_max * 3600.0) + 1e-9, dt_min) / 3600.0

    # Interpolate to common grid
    Y_aligned = []
    for Ti, Yi in zip(T_sorted, Y_sorted):
        if Ti.size < 2:
            Y_aligned.append(np.zeros_like(t_common))
        else:
            Y_aligned.append(np.interp(t_common, Ti, Yi, left=0.0, right=0.0))

    # --- Plot section ---
    ymin, ymax = float(d_sorted.min()), float(d_sorted.max())
    AMP_KM_AUTO = 0.06 * (ymax - ymin)  # auto scaling

    fig, ax = plt.subplots(figsize=(12, 8))
    for dist_km, yi in zip(d_sorted, Y_aligned):
        yi = yi - np.nanmean(yi)
        yi = yi / (np.nanmax(np.abs(yi)) or 1.0)
        ax.plot(t_common, dist_km + yi * AMP_KM_AUTO, linewidth=0.5, alpha=0.9)

    ax.set_xlabel("Time (hours)")
    ax.set_ylabel("Distance from Hunga Tonga (km)")
    ax.set_title(f"Section Plot 0.01–2 Hz • filter={FILTER_KEY}")
    ax.grid(True, alpha=0.3)

    # Lamb-wave guide line (~0.31 km/s)
    c_km_s = 0.31
    d_lamb = c_km_s * (t_common * 3600.0)
    ax.plot(t_common, d_lamb, "--", linewidth=1.0, alpha=0.8, label="Lamb ~0.31 km/s")
    ax.legend(loc="upper left")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
