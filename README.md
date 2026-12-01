# CNN-Based Stock Trend Prediction

A group project completed in 2024 for an undergraduate Financial Econometrics course, replicating selected experiments from **"(Re-)Imag(in)ing Price Trends"** by Jiang, Kelly, and Xiu (2023).

The project explores whether convolutional neural networks can extract return-predictive information from images of historical stock prices. It combines Jupyter notebooks for exploration and reporting with Python modules for data preparation, image generation, model training, and portfolio analysis.

 Computationally intensive experiments were run on the university's supercomputing platform.

This English README was added later to document the original 2024 course project. The source code and notebooks are preserved from the original submission.


## Research Workflow

1. **Prepare equity data:** Process daily U.S. stock prices, returns, trading volume, and market capitalization.
2. **Generate chart images:** Convert historical OHLC prices into grayscale charts with moving averages and volume bars.
3. **Train CNN classifiers:** Estimate the probability of a positive subsequent return.
4. **Construct portfolios:** Rank stocks by predicted probability and form decile portfolios, including a highest-minus-lowest probability long-short portfolio.
5. **Evaluate the signals:** Compare equal-weighted and value-weighted portfolio performance with momentum, reversal, and trend strategies; examine relationships with conventional stock characteristics.

## Experimental Setup

| Component | Historical implementation |
| --- | --- |
| Input windows | 5, 20, and 60 trading days |
| Prediction frequencies | Weekly, monthly, and quarterly, corresponding approximately to 5, 20, and 60 trading days |
| Main task | Binary classification of subsequent return direction |
| CNN depth | 2, 3, or 4 convolutional blocks, depending on input window |
| Ensemble | 5 independently trained models per configuration |
| Training and validation period | 2001-2010 in the current configuration |
| Out-of-sample period | 2011-2023 in the current configuration |
| Portfolio weights | Equal-weighted and value-weighted |

Training and validation observations are randomly split within the in-sample period. The implementation uses batch normalization, dropout, Adam optimization, and early stopping.

## Project Structure

See the [Conda environment configuration](code/cnn_env.yml), [original Chinese code notes](code/README.txt), and [original Chinese data notes](DATA_NOTES.zh-CN.txt).

```text
.
├── README.md                      # English repository overview
├── DATA_NOTES.zh-CN.txt            # Original Chinese data and results notes
├── code/
│   ├── main.py                         # Historical workflow entry point
│   ├── Data/
│   │   ├── dgp_config.py               # Data locations and image settings
│   │   ├── equity_data.py              # Equity data preparation and return labels
│   │   ├── chart_library.py            # Chart drawing utilities
│   │   ├── generate_chart.py           # Annual chart and time-series generation
│   │   └── chart_dataset.py            # PyTorch dataset classes
│   ├── Model/
│   │   └── cnn_model.py                # CNN and 1D CNN architectures
│   ├── Experiments/
│   │   └── cnn_experiment.py           # Training, checkpoints, and ensemble prediction
│   ├── Portfolio/
│   │   └── portfolio.py                # Portfolio construction and performance summaries
│   ├── Analysis/
│   │   ├── analysis_lib.py             # Portfolio and signal analysis
│   │   └── regression_tables.py        # Regression analysis and table generation
│   ├── Combine/                        # Prediction merging and stock characteristics
│   ├── Misc/                           # Paths, caching, and shared utilities
│   ├── CNNtrain60D20P.ipynb             # Selected historical model-run output
│   ├── table1-6（部分）.ipynb             # Selected portfolio table calculations
│   ├── table7相关关系.ipynb              # Signal-characteristic correlations
│   ├── table8.ipynb                    # Regression analysis
│   ├── picture6.ipynb                  # Strategy comparison figure
│   ├── cnn_env.yml                    # Environment configuration
│   ├── README.md                      # English project overview
│   └── README.txt                     # Original Chinese code notes
├── worrrrk/
│   ├── CACHE_DIR/                  # Small excerpts of intermediate datasets
│   └── data/processed_data/        # Processed equity data excerpt
├── 《(Re-)Imag(in)ing Price Trends》复刻报告.pdf
└── 第15组.pptx
```

## Data and Results

**Choice** is the source of the equity data. Data and archived artifacts are organized under `worrrrk/` at the repository root:

- `data/processed_data/`: processed equity data.
- `data/stocks_dataset/`: generated images and labels.
- `new_model_res/`: checkpoints and experiment outputs.
- `CACHE_DIR/`: intermediate returns, merged predictions, and stock characteristics.

The included data files are incomplete snapshots. The submission retained only the first 20 and last 20 rows of cached datasets to reduce file size. 

The accompanying Chinese course report contains the results and discussion. Selected notebooks retain outputs from earlier server runs, which may depend on data, checkpoints, and intermediate files absent from this copy.


## Reference

Jiang, J., Kelly, B., and Xiu, D. (2023). **(Re-)Imag(in)ing Price Trends.** *The Journal of Finance*, 78(6), 3193-3249. [https://doi.org/10.1111/jofi.13268](https://doi.org/10.1111/jofi.13268)

The research design and chart-based CNN approach are credited to the original authors.
