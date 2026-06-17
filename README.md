# SQUALL: Storm surge QUantile LSTM Learning

SQUALL is a probabilistic storm surge forecasting model built on Long Short-Term Memory (LSTM) networks with joint quantile learning. SQUALL directly learns multiple quantiles of the predictive distribution in a single training pass using a custom joint quantile loss function.

The model is designed for multi-step, multi-region input. Wind fields from surrounding sea regions are used as predictors alongside local wind and sea level residuals. Hyperparameters are tuned via Bayesian Optimization (BO) before the final model is trained across multiple random seeds.

The Esbjerg (Denmark) case study is included as an example.

---

## Model overview

- **Architecture**: Single LSTM followed by a dropout layer and a fully connected output layer
- **Loss function**: Joint quantile loss with peak-weighted MSE for the median — storm surge extremes receive higher weight during training
- **Uncertainty**: Probabilistic output via joint quantile regression (e.g. 10th, 50th, 90th percentiles)
- **Hyperparameter tuning**: Bayesian Optimization over hidden size, number of layers, learning rate, batch size, and quantile scaling factors
- **Input structure**: Binned time series sequences combining hourly, 6-hourly, daily and weekly averages of wind and sea level residuals across 15 spatial regions

---

## Repository structure

```
SQUALL/
├── src/
│   ├── models/LSTM/
│   │   ├── main.py                  # main training and evaluation script
│   │   ├── BO.py                    # Bayesian Optimization of hyperparameters
│   │   ├── classes/
│   │   │   ├── LSTM_dropout.py      # LSTM model definition
│   │   │   ├── losses.py            # joint quantile loss
│   │   │   ├── losses_obs_regulated.py
│   │   │   └── TimeseriesDataset.py
│   │   └── training/
│   │       └── training.py          # training loop with early stopping
│   └── utils/model_functions/       # shared utility functions
│
├── experiments/
│   └── 02b_Esbjerg/15regions/
│       ├── config.py                # full Esbjerg configuration (requires full dataset)
│       └── config_sample.py         # sample configuration (runs on data/sample/)
│
├── data/
│   ├── sample/                      # 5-year data sample for Esbjerg (2000–2004)
│   └── geodata/                     # region shapefiles
│
└── results/
    └── 02b_Esbjerg/                 # sample results for Esbjerg (one seed run)
```

---

## Getting started

### Requirements

```bash
pip install torch numpy pandas scikit-learn matplotlib bayesian-optimization
```

### Quick start with sample data

To run the model out of the box using the included 5-year sample (2000–2004):

```bash
cd experiments/02b_Esbjerg/15regions
python config_sample.py
```

### Running Bayesian Optimization

At the bottom of `config.py`, swap the import to point at BO:

```python
from BO import main as lstm_main
```

Then run:

```bash
cd experiments/02b_Esbjerg/15regions
python config.py
```

Results are written to `results/02b_Esbjerg/`.

### Training the final model

After BO, update the hyperparameters in `config.py` and switch the import back to main:

```python
from main import main as lstm_main
```

Then run again:

```bash
cd experiments/02b_Esbjerg/15regions
python config.py
```

Results, predictions, and plots are saved to a timestamped folder under `results/02b_Esbjerg/15_regions/`.

---

## Configuration

All experiment settings are controlled through `config.py`. Key parameters:

| Parameter | Description |
|---|---|
| `input_bins` | Time binning structure for the input sequences |
| `hidden_size`, `num_layers` | LSTM architecture (set by BO) |
| `quantiles` | Quantiles to predict (e.g. `[0.1, 0.5, 0.9]`) |
| `scale_quantile` | Per-quantile loss scaling |
| `scaling_factor` | Peak weighting in the loss function |
| `regions_list` | Spatial input regions |
| `include_leadtime` | Whether to include a lead time offset |

---

## Data

The model expects preprocessed CSV files with sea level residuals, reconstructed tides, and wind components (ua/va) at point and regional level. A 5-year sample dataset for Esbjerg (2000–2004) is provided in `data/sample/` to allow the model to run out of the box.

For access to the full dataset, contact vlymi@dtu.dk.

---

## Citation

This repository accompanies the following paper (currently under review):

> Mik-Meyer, V. et al. *Storm Surge Prediction Using a Surrogate Hydrodynamic Model Based on Long Short-Term Memory Networks*. (under review)

A full citation will be added upon publication.

---

## If you use this code

Please cite the accompanying paper (see Citation above).
