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

## Evaluation rules

- A recording pair is the unit of every split. All its windows stay together.
- The inner split repeats the outer grouping (condition or flow regime). Layout
  transfer uses the conditions of the source layout.
- Scaling is refitted on every inner and outer training set.
- A setting is scored by correct inner recording votes. Ties keep the first
  setting of the grid.
- Noise seeds are derived from the seed number and the recording index.

## Licence

MIT, see `LICENSE`.
