#!/usr/bin/env python3
"""

import argparse
import os
import sys
import subprocess
from pathlib import Path

def patch_data_loader(data_folder: str):
    """Import data_loader and patch the path + fn_list so downstream imports see correct files."""
    import importlib
    rp = importlib.import_module("data_loader")
    rp.path = data_folder if data_folder.endswith(os.sep) else data_folder + os.sep
    rp.fn_list = [f for f in os.listdir(rp.path) if f.lower().endswith(".h5")]
    if not rp.fn_list:
        print(f"[WARN] No .h5 files found under: {rp.path}")
    print(f"[OK] data_loader configured. {len(rp.fn_list)} HDF5 files detected.")
    return rp

def run_filters_module():
    """Import fir_filters.py so its top-level code executes (DTFT plots)."""
    import importlib
    print("[RUN] Importing fir_filters.py (this will generate DTFT plots).")
    importlib.invalidate_caches()
    importlib.import_module("fir_filters")
    print("[DONE] fir_filters.py")

def run_section_plot(which="task2g", filtered_npz="filtered_outputs.npz"):
    """Run either section_plot.py or filter_station_data.py to make the section plot."""
    if which not in ("section_plot", "filter_station_data"):
        raise ValueError("--section-mode must be 'section_plot' or 'filter_station_data'")
    script = {"section_plot":"section_plot.py", "filter_station_data":"filter_station_data.py"}.get(which, f"{which}.py")
    if not Path(script).exists():
        print(f"[SKIP] {script} not found.")
        return
    # Both scripts load the NPZ internally; ensure it exists for a nicer error if missing.
    if not Path(filtered_npz).exists():
        print(f"[WARN] filtered NPZ not found: {filtered_npz}. The script may fail.")
    print(f"[RUN] Executing {script} ...")
    # Use a subprocess so their top-level plotting code runs normally.
    subprocess.run([sys.executable, script], check=False)
    print(f"[DONE] {script}")

def run_picker(filtered_npz, data_folder, start_idx, stop_idx, session_tag, energy_window_sec):
    """Call the interactive picker in arrival_picker (click on the h2 panel)."""
    import importlib
    t3a = importlib.import_module("arrival_picker")
    # Call: loop_pick_arrivals_h2(npz_path=..., data_folder=..., ...)
    print("[RUN] Starting interactive picker (arrival_picker.loop_pick_arrivals_h2).")
    t3a.loop_pick_arrivals_h2(
        npz_path=filtered_npz,
        data_folder=data_folder,
        start_idx=start_idx,
        stop_idx=stop_idx,
        session_tag=session_tag,
        energy_window_sec=energy_window_sec,
    )
    print("[DONE] arrival_picker picker closed. Picks saved to: picks_%s.npz" % session_tag)

def run_celerity(picks_npz, filtered_npz):
    """Run the celerity regression/plot from celerity_estimation."""
    import importlib
    t3b = importlib.import_module("celerity_estimation")
    print("[RUN] Computing celerity fit/plot (celerity_estimation.plot_celerity_celerity_estimation).")
    t3b.plot_celerity_celerity_estimation(
        picks_path=picks_npz,
        filtered_path=filtered_npz,
    )
    print("[DONE] celerity_estimation celerity analysis.")

def main():
    p = argparse.ArgumentParser(description="Run the DSP project scripts together.")
    p.add_argument("--data-folder", type=str, required=True, help="Folder containing raw .h5 files (used by data_loader).")
    p.add_argument("--filtered-npz", type=str, default="filtered_outputs.npz", help="Path to filtered NPZ with keys data,y1,y2,y3,lats,lons,dt,fn_list.")
    p.add_argument("--picks-npz", type=str, default=None, help="Path to existing picks (default: picks_<session_tag>.npz).")
    p.add_argument("--session-tag", type=str, default="run1_picks_h2", help="Session tag for saving new picks: picks_<tag>.npz")
    p.add_argument("--start-idx", type=int, default=0, help="Start index for interactive picking.")
    p.add_argument("--stop-idx", type=int, default=None, help="Stop index (exclusive) for interactive picking.")
    p.add_argument("--energy-window-sec", type=float, default=0.5, help="Energy window for h2 energy display (seconds).")

    p.add_argument("--filters", action="store_true", help="Run fir_filters.py (DTFT plots).")
    p.add_argument("--section", action="store_true", help="Run section plot script (see --section-mode).")
    p.add_argument("--section-mode", type=str, default="section_plot", choices=["section_plot", "filter_station_data"], help="Which section plotting script to execute.")
    p.add_argument("--picks", action="store_true", help="Open the interactive picker (arrival_picker).")
    p.add_argument("--celerity", action="store_true", help="Run celerity regression/plot (celerity_estimation).")

    args = p.parse_args()

    data_folder = os.path.abspath(args.data_folder)
    filtered_npz = os.path.abspath(args.filtered_npz)
    picks_npz = os.path.abspath(args.picks_npz) if args.picks_npz else os.path.abspath(f"picks_{args.session_tag}.npz")

    if not os.path.isdir(data_folder):
        print(f"[ERROR] --data-folder not found: {data_folder}")
        sys.exit(2)

    # Ensure local modules can be found
    sys.path.insert(0, os.getcwd())

    # 1) Patch data_loader globals so downstream imports see the right files
    rp = patch_data_loader(data_folder)

    # 2) (Optional) DTFT plots (fir_filters.py)
    if args.filters:
        try:
            run_filters_module()
        except Exception as e:
            print(f"[WARN] fir_filters.py failed: {e}")

    # 3) (Optional) Section plot
    if args.section:
        try:
            run_section_plot(which=args.section_mode, filtered_npz=filtered_npz)
        except Exception as e:
            print(f"[WARN] Section plotting failed: {e}")

    # 4) (Optional) Interactive picker
    if args.picks:
        try:
            run_picker(
                filtered_npz=filtered_npz,
                data_folder=data_folder,
                start_idx=args.start_idx,
                stop_idx=args.stop_idx,
                session_tag=args.session_tag,
                energy_window_sec=args.energy_window_sec,
            )
        except Exception as e:
            print(f"[WARN] Picker failed/closed: {e}")

    # 5) (Optional) Celerity analysis
    if args.celerity:
        if not os.path.exists(picks_npz):
            print(f"[ERROR] Picks file not found: {picks_npz}\n       (Set --picks to create it, or pass --picks-npz)")
        else:
            try:
                run_celerity(picks_npz=picks_npz, filtered_npz=filtered_npz)
            except Exception as e:
                print(f"[WARN] Celerity analysis failed: {e}")

    print("[DONE] All selected steps completed.")

if __name__ == "__main__":
    main()
