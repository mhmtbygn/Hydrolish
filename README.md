# Hydrolish

Multi-resolution spectral-slope coding of paired hydrophone recordings, with
grouped, nested evaluation of leak classifiers.

Repository: https://github.com/mhmtbygn/Hydrolish

## Contents

| Path | Purpose |
|---|---|
| `hydrolish/data.py` | reads the raw recordings and counts digital rail samples |
| `hydrolish/code.py` | Welch spectra, band levels, slopes and ternary symbols |
| `hydrolish/protocols.py` | outer splits and inner groups |
| `hydrolish/svm.py` | nested SVM, window votes and tie rules |
| `hydrolish/rocket.py` | MiniROCKET reference |
| `experiments/` | one script per experiment; each writes JSON to `results/` |
| `tests/` | unit tests on synthetic data |

## Data

The recordings are not included. Download `Hydrophone.zip` from
[Mendeley Data, version 2](https://doi.org/10.17632/xw44wv2g88.2) (CC BY 4.0).
Do not unpack the file.

## Run

```bash
python3 -m pip install -r requirements.txt
PYTHONPATH=. python3 -m pytest tests
./run_all.sh path/to/Hydrophone.zip 4
```

The results were produced with Python 3.13. Each script uses one thread, and
the second argument of `run_all.sh` sets the number of parallel jobs.

## Scripts and outputs

Every script writes JSON files to `results/`. File names start with the prefix below.

| Script | Output prefix | Content |
|---|---|---|
| `audit.py` | `archive` | file audit, recording table, rail samples |
| `run_svm.py` | `svm_` | nested SVM: selected setting and all window labels of every outer fold |
| `run_rocket_grouped.py` | `rocketg_` | MiniROCKET, ridge penalty from grouped inner recording votes, window labels per fold |
| `run_rocket.py` | `rocket_` | MiniROCKET, ridge penalty from leave-one-window-out validation |
| `run_calib.py`, `run_calibrocket.py` | `calib_` | accuracy of every subset of labelled local conditions |
| `run_healthy.py` | `healthy` | screening with healthy references only |
| `run_omitted.py` | `omitted_` | votes and scores per recording when a leak type and a condition are withheld |
| `run_mahalanobis.py` | `mahalanobis_` | components of the Mahalanobis score |
| `run_noise.py` | `noise_`, `noiselin_` | correct pairs per seed and noise level; `noiselin_` uses one fixed linear kernel |
| `run_lag_clip.py` | see script | imposed channel lag, removal of windows with rail samples |
| `run_explain_nn.py`, `run_explain_svm.py` | `explain_nn`, `explain_svm` | group shares pooled over test windows, group deletion, 100 random deletions |
| `run_explain_recordings.py` | `explain_recordings_` | one explanation per tested recording, linear and RBF folds |
| `run_session.py` | `session_` | data of one inspection session |
| `run_inner.py`, `run_1nn.py`, `run_stability.py`, `timing.py` | see script | inner split comparison, reference matching, profile stability, processing time |
| `summarise.py` | `summary` | counts, F1, McNemar tests, risk-coverage |

### Recording explanation

A pooled group share sums positive margin terms over all test windows. A recording
explanation averages signed terms over the windows that voted for the recording
label. Each record of `explain_recordings_*.json` holds:

- `protocol`, `fold`, `recording`, `true`, `label`, `kernel`, `C`
- `votes`, `vote_share`, `supporting_windows`, `rivals` (windows per rival class)
- `mean_margin`, `mean_bias`, `residual` (margin minus bias minus summed terms)
- linear folds: `by_frequency_bin_125Hz`, `by_resolution`, `by_type`, `by_threshold_dB`
- RBF folds: `by_support_vector_class`, `largest_reference_recordings`, `largest_support_vectors`

## Evaluation rules

- A recording pair is the unit of every split. All its windows stay together.
- The inner split repeats the outer grouping (condition or flow regime). Layout
  transfer uses the conditions of the source layout.
- Scaling is refitted on every inner and outer training set.
- A setting is scored by correct inner recording votes. Ties keep the first
  setting of the SVM grid and the strongest ridge penalty of MiniROCKET.
- Reference results that come from other software are not reproduced by this code.
- Noise seeds are derived from the seed number and the recording index.

## Licence

MIT, see `LICENSE`.
