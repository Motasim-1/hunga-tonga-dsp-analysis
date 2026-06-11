import numpy as np
import matplotlib.pyplot as plt
from data_loader import circle_distance


def plot_celerity(
    picks_path: str = "picks_run1_picks_h2.npz",
    filtered_path: str = "filtered_outputs.npz",
    tonga_latlon: tuple[float, float] = (-20.55, -175.38),
    physics_gate: tuple[float, float] = (0.28, 0.34),  # km/s
    mad_thresh: float = 3.0,
) -> float:

    # --- load data ---
    P = np.load(picks_path, allow_pickle=True)
    F = np.load(filtered_path, allow_pickle=True)
    picked_sec = np.asarray(P["picked_sec"], float)  # seconds
    lats = np.asarray(F["lats"], float)
    lons = np.asarray(F["lons"], float)

    # --- distances (km) ---
    n = len(lats)
    dist_km = circle_distance(n, lats, lons, tonga_latlon)

    # --- valid picks ---
    valid = ~np.isnan(picked_sec)
    if not np.any(valid):
        raise RuntimeError("No valid picks found.")
    T_sec = picked_sec[valid]
    D_km = dist_km[valid]

    # --- physics gate on apparent speed (km/s) ---
    v_kms = D_km / T_sec
    keep_phys = (v_kms >= physics_gate[0]) & (v_kms <= physics_gate[1])
    if np.count_nonzero(keep_phys) < 2:
        raise RuntimeError("Too few points after physics gate.")
    T1, D1 = T_sec[keep_phys], D_km[keep_phys]

    # --- robust MAD filter on residuals of through-origin fit ---
    v0 = (T1 @ D1) / (T1 @ T1)  # km/s (preliminary)
    resid = D1 - v0 * T1
    MAD = np.median(np.abs(resid))
    MADN = 1.4826 * MAD
    keep_rob = (
        np.ones_like(T1, bool) if MADN == 0 else (np.abs(resid) <= mad_thresh * MADN)
    )

    # final inliers
    inliers = keep_phys.copy()
    inliers[keep_phys] = keep_rob
    outliers = ~inliers

    # --- final fit (through origin) on inliers ---
    T_fit, D_fit = T_sec[inliers], D_km[inliers]
    if T_fit.size < 2:
        raise RuntimeError("Too few inliers for fitting.")
    v_hat_kms = (T_fit @ D_fit) / (T_fit @ T_fit)  # km/s
    v_hat = float(v_hat_kms * 1000.0)  # m/s

    # --- plot ---
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(T_sec[inliers] / 3600.0, D_km[inliers], s=20, label="inliers")
    ax.scatter(
        T_sec[outliers] / 3600.0, D_km[outliers], s=40, marker="x", label="outliers"
    )

    tgrid_h = np.linspace(0.0, (T_sec.max() / 3600.0) * 1.05, 300)
    dgrid_km = (v_hat / 1000.0) * (tgrid_h * 3600.0)
    ax.plot(tgrid_h, dgrid_km, "--", label=f"fit: v = {v_hat:.0f} m/s")

    ax.set_xlabel("Travel time (hours)")
    ax.set_ylabel("Distance (km)")
    ax.set_title("Travel Time vs Distance (Celerity Fit)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.show()

    print(f"Celerity = {v_hat:.1f} m/s (inliers = {T_fit.size})")
    return v_hat


plot_celerity()
