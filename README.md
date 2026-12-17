# Sig-Wasserstein GANs for Time Series Generation

**ORIE 5600 project:** Luca Guillon, Casper Liao, Manthan Patel

We implement and test the Sig-Wasserstein GAN of
Ni, Szpruch, Sabate-Vidales, Xiao, Wiese & Liao (2021), *Sig-Wasserstein GANs for Time Series Generation*, ICAIF '21.

**The idea.** Each path is summarized by its *signature*, a list of iterated integrals that describes its shape.
The distance between real and generated data is the l2 distance between their average signatures (**Sig-W1**).
It has a closed form, so the generator trains without a discriminator. We compare it with a standard WGAN-GP that uses the same generator.

## Notebooks

Read them in this order. All three share the same signature code, loss, models, training loops and metrics.

| Notebook | What it does | Runs on |
|---|---|---|
| [`sig_wgan_gbm.ipynb`](sig_wgan_gbm.ipynb) | **The base notebook.** Simulates 3-D correlated GBM, implements signatures and Sig-W1 from scratch, checks them against known cases, trains Sig-WGAN and WGAN-GP, and sweeps the number of time steps N_T = 10, 20, 50, 100. One seed. | CPU (about 50 min) |
| [`sig_wgan_gbm_gpu.ipynb`](sig_wgan_gbm_gpu.ipynb) | The same notebook run on a GPU, plus **§12: the N_T sweep repeated over 5 seeds** to check that the results are not luck. | Colab T4 (about 40 min) |
| [`sig_wgan_sp500_gpu.ipynb`](sig_wgan_sp500_gpu.ipynb) | The same code on **real data**: daily S&P 500 and Dow Jones (2005–2020) in 10-day windows, over 5 seeds. Adds checks for fat tails and volatility clustering. | Colab T4 |

Each notebook has a `QUICK = True` switch in §1 for a short test run.

## Other files

| Path | Contents |
|---|---|
| `results_multiseed.csv` | GBM: one row per run (N_T, model, seed, the three metrics, training time) |
| `results_multiseed_sp500.csv` | S&P 500 and Dow: the same columns |
| `figures/` | Plots exported from the two GPU notebooks; [`figures/README.md`](figures/README.md) says which section each comes from |
| `Sig_Wasserstein_GANs_Beginners_Guide.pdf` | Our study guide to the paper |

## How to run

1. Open a notebook in Jupyter or Google Colab. For the GPU notebooks, choose *Runtime → Change runtime type → T4 GPU*.
2. Install the requirements if needed: `pip install torch numpy pandas matplotlib`. The S&P notebook also needs `yfinance`.
3. Run all cells.

The S&P data is not in the repo (`data/` is gitignored). On its first run the S&P notebook downloads it from Yahoo Finance and saves it to `data/sp500_dji_close.csv`; later runs read that file.

## Main results

All metrics are on held-out test data, and lower is better. The **noise floor** is real training data scored against real test data, which is about the best any generator can do. Values are means over 5 seeds.

| Experiment | Marginal W1: Sig-WGAN / WGAN-GP / floor | Correlation error: Sig-WGAN / WGAN-GP / floor |
|---|---|---|
| GBM, N_T = 10 | 0.014 / 0.043 / 0.009 | 0.051 / 0.180 / 0.037 |
| GBM, N_T = 20 | 0.014 / 0.082 / 0.009 | 0.044 / 0.226 / 0.038 |
| GBM, N_T = 50 | 0.014 / 0.118 / 0.009 | 0.048 / 0.320 / 0.039 |
| GBM, N_T = 100 | 0.023 / 0.118 / 0.009 | 0.117 / 0.216 / 0.039 |
| S&P 500 and Dow, N_T = 10 | 0.0054 / 0.0215 / 0.0032 | 0.042 / 0.358 / 0.040 |

- **Sig-WGAN beats WGAN-GP on every metric in every run:** 20 of 20 on GBM and 5 of 5 on S&P. WGAN-GP's training oscillates and varies a lot across seeds.
- **On GBM, Sig-WGAN is close to the noise floor up to N_T = 50** and gets worse at N_T = 100, as the paper also reports for the LSTM generator.
- **On S&P it matches the correlations but not the stylized facts.** Excess kurtosis is about 1 for Sig-WGAN against 11–22 in the real data, and it does not reproduce volatility clustering.
- **Sig-WGAN is slower than WGAN-GP in our code:** 1.2× to 7.8× on GPU, growing with N_T, because our signature computation processes one path segment at a time.
- **Logsig-RNN generator (one seed):** it helped on GBM (correlation error 0.034, at the floor) but not on S&P.

## Caveats

- Sig-W1 is the quantity Sig-WGAN trains on, so the marginal and correlation metrics are the fair comparison.
- The WGAN-GP baseline got light tuning and 1,000 generator updates; the paper uses 2,500.
- The seeds change only the model's initialization and training noise. The data and the train/test split are fixed.
- The paper's S&P data (Oxford-Man Realized Library) is discontinued, so we use Yahoo Finance closes, and numbers will not match the paper exactly.
- These choices are ours, not the paper's:
  - the path transform (scaling, time augmentation and lead-lag) applied before taking signatures;
  - an MLP critic with gradient penalty for WGAN-GP;
  - a separate learning rate for each method;
  - a correlation metric averaged rather than summed.
