# Heavy Precipitation Detection from GNSS Zenith Wet Delay

MSc Geomatics Engineering Semester Project 1 at ETH Zurich (Space Geodesy Group, 2025).

**Author:** Dev Shree Saini

## Overview

Ground GNSS receivers continuously measure **Zenith Wet Delay (ZWD)**, which tracks integrated atmospheric water vapour overhead at high temporal resolution. This repository contains the data preparation, baseline benchmarks, and PyTorch deep learning models built to detect short-term heavy rainfall across ~3,200 European GNSS stations using GNSS ZWD and ERA5 reanalysis data (NetCDF/GRIB).

Under identical train/test splits, the **PyTorch LSTM** achieved the best overall performance (**F1 0.70**), outperforming 1D U-Net, XGBoost, Linear SVM, and regression baselines. The workflow was later scaled during my Research Assistant work in the Space Geodesy group to 12 years across ~5,500 European stations and presented at the Swiss Geoscience Meeting in Bern (Dec 2025).

## Pipeline

```text
GNSS ZWD + ERA5 (NetCDF/GRIB)
  -> Data Exploration & Alignment
  -> Temporal Windowing & Feature Prep
  -> Baselines (LinReg, Linear SVM, XGBoost) & Deep Learning (1D U-Net, LSTM)
  -> Per-Station Heavy-Rainfall Evaluation
```

## Contents

| Step | Files |
|---|---|
| Data Exploration & Prep | `1. Data_Exploration.ipynb`, `2. ZWD Data Prep.ipynb`, `3. Precipitation Data Prep.ipynb`, `8. Temp Data Prep.ipynb` |
| Classical Baselines | `4. Subset LinReg + Visualization.ipynb`, `5. Full Dataset LinReg + Visualization.ipynb`, `6. Subset Linear SVM + XGB_Base.ipynb`, `7. Full Dataset Linear SVM + XGB_Base .ipynb`, `9. XGB-Plus (Temp Data).ipynb` |
| 1D U-Net (PyTorch) | `10. UNet Model.py`, `11. Test_UNet.py`, `12. UNet Result Visualization.ipynb` |
| RainLSTM (PyTorch) | `13. RainLSTM Model.py`, `14.Test_RainLSTM.py`, `15. LSTM result Visualization.ipynb` |

## Links

- **Interactive Station Explorer (517 test stations):** [devam29.github.io/gnss_map_visualization](https://devam29.github.io/gnss_map_visualization/)
- **Project Page:** [devam29.github.io/projects/gnss-precipitation.html](https://devam29.github.io/projects/gnss-precipitation.html)
- **ETH Research Collection Report:** [hdl.handle.net/20.500.11850/740422](https://www.research-collection.ethz.ch/handle/20.500.11850/740422)

## License

See [LICENSE](LICENSE).
