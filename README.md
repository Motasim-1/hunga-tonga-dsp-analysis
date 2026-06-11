# Hunga Tonga DSP Analysis

Python-based signal processing project for analyzing atmospheric pressure recordings from the 2022 Hunga Tonga eruption.

This repository focuses on the technical implementation: FIR filtering, convolution, FFT/DTFT frequency-response analysis, section-plot visualization, and celerity estimation. The raw HDF5 station data is not included because of size and distribution restrictions.

## Features

- FIR low-pass, band-pass, and high-pass filtering
- Direct convolution implementation and comparison with NumPy
- FFT/DTFT-based frequency-response analysis
- Great-circle distance calculation using the haversine formula
- Section plot visualization of global wave arrivals
- Arrival-time picking and celerity estimation
- Python-based analysis workflow using NumPy, Matplotlib, h5py, and geospatial tools

## Repository Structure

```text
hunga-tonga-dsp-analysis/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── .gitkeep
├── figures/
│   └── .gitkeep
└── src/
    ├── data_loader.py
    ├── fir_filters.py
    ├── filter_station_data.py
    ├── section_plot.py
    ├── arrival_picker.py
    ├── celerity_estimation.py
    ├── compare_filters.py
    ├── coeffs.py
    └── run_analysis.py
```

## Data

Raw `.h5` files are not included in this repository.


Then pass the path to the analysis scripts.


## Main Technologies

Python, NumPy, Matplotlib, h5py, digital signal processing, FIR filters, FFT, convolution, geospatial distance calculations.

