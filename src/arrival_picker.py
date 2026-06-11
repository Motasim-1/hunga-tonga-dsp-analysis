import os
import numpy as np
import h5py
import matplotlib.pyplot as plt


# -------- helpers --------
def _norm1d(x, target_len=None):
    """
    Convert input array to 1D float and optionally pad/truncate to target length.
    """
    x = np.asarray(x, float).ravel()
    if target_len is not None:
        if x.size < target_len:
            x = np.pad(x, (0, target_len - x.size), mode="constant")
        elif x.size > target_len:
            x = x[:target_len]
    return x


def _as_list(arr):
    """
    Convert np.ndarray of traces into a list of 1D arrays.
    Handles object arrays, 2D arrays, or single 1D arrays.
    """
    arr = np.asarray(arr, dtype=object)
    if arr.dtype == object:
        return [np.asarray(a, float).ravel() for a in arr]
    if arr.ndim == 2:
        return [np.asarray(a, float).ravel() for a in arr]
    if arr.ndim == 1:
        return [np.asarray(arr, float).ravel()]
    raise ValueError("Unsupported array shape/dtype.")


def _read_raw_from_h5(data_folder, filename, target_len=None):
    """
    Read waveform directly from HDF5 file.

    Parameters
    ----------
    data_folder : str
        Path to folder containing HDF5 files.
    filename : str
        Name of the HDF5 file.
    target_len : int, optional
        If given, pad/truncate waveform to this length.

    Returns
    -------
    np.ndarray
        1D waveform array.
    """
    full = os.path.join(data_folder, filename)
    with h5py.File(full, "r") as f:
        g = list(f.keys())[0]
        d = list(f[g].keys())[0]
        x = f[f"/{g}/{d}"][()]
    return _norm1d(x, target_len=target_len)


def _short_time_energy(y, win_samps):
    """
    Compute normalized short-time energy of signal y.

    Parameters
    ----------
    y : np.ndarray
        Input signal.
    win_samps : int
        Window length in samples.

    Returns
    -------
    np.ndarray
        Energy curve normalized to [0, 1].
    """
    if win_samps < 1:
        win_samps = 1
    y2 = y * y
    E = np.convolve(y2, np.ones(int(win_samps), float), mode="same")
    m = np.nanmax(E) if E.size else 0.0
    return E / m if m > 0 else E


# -------- picker (click on h2) --------
def loop_pick_arrivals_h2(
    npz_path="filtered_all.npz",
    data_folder="/Users/mutasim/Desktop/my_project/project_data",
    start_idx=0,
    stop_idx=None,
    session_tag="run1_picks_h2",
    energy_window_sec=0.5,
):
    """
    Interactive picker for arrival times on h2-filtered traces.

    Shows 5 panels for each trace:
      - raw waveform
      - h1-filtered trace
      - h2-filtered trace (click panel to pick)
      - h3-filtered trace
      - short-time energy of h2

    User clicks once on the h2 panel to select arrival time.
    Press 's' to skip a trace.
    Picks are saved incrementally to NPZ file `picks_<session_tag>.npz`.

    Parameters
    ----------
    npz_path : str
        Path to NPZ file with filtered traces and metadata.
    data_folder : str
        Path to raw HDF5 files.
    start_idx : int
        Starting trace index.
    stop_idx : int or None
        Ending trace index (exclusive). If None, uses all traces.
    session_tag : str
        Tag for saved NPZ file, e.g. "run1_picks_h2".
    energy_window_sec : float
        Window size in seconds for short-time energy of h2.

    Output (saved NPZ)
    ------------------
    picked_idx : np.ndarray
        Sample indices of picks.
    picked_sec : np.ndarray
        Picked arrival times in seconds.
    processed_indices : np.ndarray
        Indices of traces that were processed.
    fn_list : list
        Filenames of traces.
    dt : float or np.ndarray
        Sampling interval(s).
    """
    if not os.path.exists(npz_path):
        raise FileNotFoundError(f"NPZ not found: {npz_path}")
    if not os.path.isdir(data_folder):
        raise NotADirectoryError(f"Data folder not found: {data_folder}")

    # Load filtered data
    Z = np.load(npz_path, allow_pickle=True)
    RAW_all = _as_list(Z["data"])
    Y1_all = _as_list(Z["y1"])
    Y2_all = _as_list(Z["y2"])
    Y3_all = _as_list(Z["y3"])

    # dt can be scalar or per-trace
    dt_in = Z["dt"]
    if np.ndim(dt_in) == 0:
        dt_scalar, dt_list = float(dt_in), None
    else:
        dt_scalar, dt_list = None, np.asarray(dt_in, float).ravel()

    names = (
        list(Z["fn_list"])
        if "fn_list" in Z
        else [f"trace_{i:05d}" for i in range(len(RAW_all))]
    )

    N = len(RAW_all)
    if stop_idx is None or stop_idx > N:
        stop_idx = N

    # Prepare output file (resume if exists)
    out_file = f"picks_{session_tag}.npz"
    if os.path.exists(out_file):
        P = np.load(out_file, allow_pickle=True)
        picked_idx = np.array(P["picked_idx"], float)
        picked_sec = np.array(P["picked_sec"], float)
        processed = set(np.array(P["processed_indices"], int).tolist())
        if picked_idx.size != N:
            picked_idx = np.full(N, np.nan)
            picked_sec = np.full(N, np.nan)
            processed = set()
    else:
        picked_idx = np.full(N, np.nan)
        picked_sec = np.full(N, np.nan)
        processed = set()

    def _save():
        """
        Save picks to compressed NPZ file.
        """
        np.savez_compressed(
            out_file,
            picked_idx=picked_idx,
            picked_sec=picked_sec,
            processed_indices=np.array(sorted(processed), dtype=int),
            fn_list=np.array(names, dtype=object),
            dt=dt_in,
        )

    for i in range(start_idx, stop_idx):
        name = names[i]

        # Align lengths
        L = max(len(RAW_all[i]), len(Y1_all[i]), len(Y2_all[i]), len(Y3_all[i]))
        y1 = _norm1d(Y1_all[i], target_len=L)
        y2 = _norm1d(Y2_all[i], target_len=L)  # picking on this
        y3 = _norm1d(Y3_all[i], target_len=L)

        dt = dt_scalar if dt_list is None else float(dt_list[i])
        t = np.arange(L, dtype=float) * dt

        # Try raw from HDF5, fallback to NPZ
        try:
            if "fn_list" in Z:
                x_raw = _read_raw_from_h5(data_folder, name, target_len=L)
                raw_label = "raw (h5)"
            else:
                raise RuntimeError("fn_list missing; using NPZ raw.")
        except Exception:
            x_raw = _norm1d(RAW_all[i], target_len=L)
            raw_label = "raw (npz)"

        # Compute short-time energy of h2
        win_samps = max(1, int(round(energy_window_sec / dt)))
        E = _short_time_energy(y2, win_samps)

        # Plot panels
        fig, axs = plt.subplots(5, 1, figsize=(12, 10), sharex=True)
        fig.suptitle(f"{name} | idx={i}")

        axs[0].plot(t, x_raw)
        axs[0].set_ylabel(raw_label)
        axs[1].plot(t, y1)
        axs[1].set_ylabel("h1")
        axs[2].plot(t, y2)
        axs[2].set_ylabel("h2 (click)")
        axs[3].plot(t, y3)
        axs[3].set_ylabel("h3")
        axs[4].plot(t, E)
        axs[4].set_ylabel(f"Energy(h2)\nwin={energy_window_sec:.3g}s")

        for ax in axs:
            ax.grid(True, alpha=0.3)
            if not np.isnan(picked_sec[i]):
                ax.axvline(picked_sec[i], ls="-.", lw=1.0, color="tab:red", alpha=0.9)

        axs[-1].set_xlabel("Time (s)")
        axs[2].set_facecolor("#fffbea")

        vline = axs[2].plot([np.nan, np.nan], [0, 1], ls="--", lw=1, color="k")[0]

        def _on_move(event):
            """
            Update moving vertical guide line on h2 panel while hovering.
            """
            if event.inaxes is axs[2] and (event.xdata is not None):
                y0, y1_ = axs[2].get_ylim()
                vline.set_data([event.xdata, event.xdata], [y0, y1_])
                vline.set_visible(True)
                fig.canvas.draw_idle()
            else:
                vline.set_visible(False)
                fig.canvas.draw_idle()

        def _on_key(event):
            """
            Handle keyboard input:
            's' → skip current trace.
            """
            if event.key in ("s", "S"):
                plt.close(fig)

        # Connect events
        cid_move = fig.canvas.mpl_connect("motion_notify_event", _on_move)
        cid_key = fig.canvas.mpl_connect("key_press_event", _on_key)

        plt.tight_layout(rect=[0, 0, 1, 0.95])
        plt.sca(axs[2])
        plt.show(block=False)

        try:
            pts = plt.ginput(1, timeout=-1)  # wait for one click
        except Exception:
            pts = []
        finally:
            fig.canvas.mpl_disconnect(cid_move)
            fig.canvas.mpl_disconnect(cid_key)
            plt.close(fig)

        if len(pts) == 1:
            x_click = pts[0][0]
            j = int(np.argmin(np.abs(t - x_click)))
            picked_idx[i] = j
            picked_sec[i] = t[j]
            processed.add(i)
            _save()
