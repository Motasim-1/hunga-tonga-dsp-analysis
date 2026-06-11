import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from data_loader import parse


# Hunga Tonga (ca.)
HUNGA_LAT, HUNGA_LON = -20.546, -175.390

FILTER_KEY = "y2"

GD_SAMPLES = None

# Skaleringsfaktor: hvor "høye" bølgene skal tegnes i km
AMP_KM = 20.0

TMAX_SEC = None


def haversine_km(lat1, lon1, lat2, lon2):
    """Haversine-avstand i km, vektoriserbar."""
    R = 6371.0
    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)
    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * (
        np.sin(dlon / 2.0) ** 2
    )
    c = 2 * np.arcsin(np.sqrt(a))
    return R * c


# --- Last data ---
npz_path = Path("filtered_outputs.npz")
if not npz_path.exists():
    raise FileNotFoundError(f"Fant ikke {npz_path.resolve()}")

Z = np.load(npz_path, allow_pickle=True)
required = {"data", "lats", "lons", "dt", FILTER_KEY}
missing = required - set(Z.files)
if missing:
    raise KeyError(f"Mangler nøkler i NPZ: {sorted(missing)}. Filer i NPZ: {Z.files}")

X = np.asarray(Z["data"])
Y = np.asarray(Z[FILTER_KEY])  # (N_stasjoner, N_samples) – filtrert data vi skal plotte
lats = np.asarray(Z["lats"]).astype(float).ravel()
lons = np.asarray(Z["lons"]).astype(float).ravel()
dt = np.asarray(Z["dt"]).astype(float)

N_sta, N = Y.shape

if dt.size == 1:
    dt_vec = np.full(N_sta, float(dt))
elif dt.size == N_sta:
    dt_vec = dt
else:
    raise ValueError(f"dt har form {dt.shape}, forventet skalar eller ({N_sta},).")


t_hours_max = 0.0
T_hours_list = []
Y_proc = []

for i in range(N_sta):
    ti = np.arange(Y.shape[1]) * dt_vec[i]  # sek
    if TMAX_SEC is not None:
        m = ti <= TMAX_SEC
        yi = Y[i, m]
        ti = ti[m]
    else:
        yi = Y[i]

    # Normaliser per trace (for tydelig seksjon)
    denom = np.max(np.abs(yi)) if np.any(np.isfinite(yi)) else 1.0
    if denom == 0:
        denom = 1.0
    yi = yi / denom

    T_hours_list.append(ti / 3600.0)
    Y_proc.append(yi)
    t_hours_max = max(t_hours_max, (ti[-1] / 3600.0) if ti.size else 0.0)

# Avstander (km) Hunga → stasjoner
dists_km = haversine_km(HUNGA_LAT, HUNGA_LON, lats, lons)

# Sortér etter avstand
order = np.argsort(dists_km)
d_sorted = dists_km[order]
T_sorted = [T_hours_list[i] for i in order]
Y_sorted = [Y_proc[i] for i in order]

dt_min = float(np.min(dt_vec))
t_common = np.arange(0.0, (t_hours_max * 3600.0) + 1e-9, dt_min) / 3600.0  # timer

Y_aligned = []
for Ti, Yi in zip(T_sorted, Y_sorted):
    if Ti.size < 2:
        Y_aligned.append(np.zeros_like(t_common))
    else:

        y_interp = np.interp(t_common, Ti, Yi, left=0.0, right=0.0)
        Y_aligned.append(y_interp)

# --- Plot seksjon ---
fig, ax = plt.subplots(figsize=(12, 8))

for dist_km, yi in zip(d_sorted, Y_aligned):
    ax.plot(t_common, dist_km + yi * AMP_KM, linewidth=0.2)

ax.set_xlabel("Tid (timer)")
ax.set_ylabel("Avstand fra Hunga Tonga (km)")
ax.set_title(f"Seksjonsplott 0.01–2 Hz • filter={FILTER_KEY}")
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
