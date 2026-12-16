# Low-Latency ITCH Neural Trading Pipeline

A research implementation for reconstructing Nasdaq equity order books from
TotalView-ITCH data and developing a confidence-gated neural inference engine
that can later be reproduced in embedded C and FPGA RTL.

> This repository is an academic research project. It is not a live trading
> system and does not provide investment advice.

## Current status

The first verified Python reference implementation is complete:

- parsing of core Nasdaq TotalView-ITCH 5.0 order and trade messages;
- replay of raw or gzip-compressed, length-prefixed historical files;
- visible limit-order-book reconstruction for a selected stock;
- best-bid and best-offer CSV export; and
- standard-library unit tests for decoding, book consistency and training-data splits.

The optional training pipeline builds top-of-book features and prediction labels
and evaluates a small neural model alongside two baselines. The cross-session
experiment compares class weighting and tests a floating-point confidence
gate. Fixed-point inference, embedded C and RTL are future stages.

## Architecture

```mermaid
flowchart LR
    A[Historical ITCH data] --> B[Binary parser]
    B --> C[Order-book reconstruction]
    C --> D[Feature extraction]
    D --> E[Neural inference]
    E --> F[Confidence gate]
    F --> G[Directional signal or no action]

    subgraph Software reference
        B
        C
        D
        E
        F
    end

    subgraph Later hardware target
        H[INT8 inference RTL]
        I[RTL confidence gate]
    end

    D -. fixed feature vector .-> H
    H --> I
```

The FPGA boundary begins at a fixed-size feature vector. Parsing and order-book
reconstruction remain in Python initially and may later run on the ARM side of
a Zynq device.

## Repository layout

```text
.
├── src/itch_pipeline/      Python package
├── tests/                  Unit tests
├── docs/                   Architecture and implementation plan
├── experiments/            Dated scripts for reproducing figures
├── data/                   Instructions for local market data
├── embedded/               Future fixed-point C implementation
├── rtl/                    Future FPGA RTL and testbenches
├── test_vectors/           Shared Python/C/RTL verification vectors
└── .github/workflows/      Continuous integration
```

## Requirements

- Python 3.11 or newer
- Replay and unit tests use the Python standard library.
- Training and plotting require the optional `ml` dependencies.

## Run the tests

In PowerShell, from the repository root:

```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -v
```

## Replay a historical file

```powershell
$env:PYTHONPATH = "src"
python -m itch_pipeline.replay path\to\itch_file.gz --symbol AAPL > aapl_bbo.csv
```

The input may be raw or gzip-compressed and is expected to contain ITCH
payloads preceded by two-byte, big-endian lengths. Output prices use Nasdaq
`price_4` integer units, where one unit is $0.0001. The exact midpoint is
exported as twice the midpoint (`mid_price_x2`) to avoid floating-point
rounding.

## Train a first prediction model

### Run a batch in VS Code

Open `run_batch.py` in VS Code and select a Python 3.11+ interpreter. If that
interpreter needs dependencies, run the following once from the
repository root using the same interpreter:

```powershell
python -m pip install -e ".[ml]"
```

Edit the settings at the top of the file for the session, symbol, input and
time window, then click **Run Python File**. You can also run
`python run_batch.py` in a terminal. The defaults rerun the 30 January 2020 QQQ
sample and compare it with 30 December 2019. `SOURCE` can be a raw ITCH file, a
gzip ITCH file, a replay CSV or a Nasdaq sample archive HTTPS URL. The script
caches the selected symbol for a URL and cutoff, so rerunning the same settings
can reuse the local capture. URL capture reads a bounded prefix of the archive.
For a later or longer window, point `SOURCE` at a local full-session file.
Use a matching earlier metrics JSON for comparison, or set
`REFERENCE_RESULTS = None` to run a standalone batch.

To rebuild the reference from the exchange archive on a fresh checkout:

```powershell
python run_batch.py --source "https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/12302019.NASDAQ_ITCH50.gz" --session 2019-12-30 --no-reference
```

Each run writes `quotes.csv`, `metrics.json` and `comparison.csv`
under `results/<symbol>_<session>/`. The three PNGs show model scores,
neural-model confusion matrices and the reconstructed best-bid/ask trace. The comparison uses each
session's own chronological holdout and reports per-class recall alongside
accuracy and macro-F1. Set `OUTPUT_DIR` or pass `--output-dir` to keep
multiple experiments on the same date in separate folders.

### Run replay and training separately

From a Python environment with the optional modelling dependencies installed:

```powershell
python -m pip install -e ".[ml]"
python -m itch_pipeline.replay data\session.itch.gz --symbol QQQ | Out-File -Encoding utf8 data\qqq_bbo.csv
python -m itch_pipeline.train data\qqq_bbo.csv --start 09:30 --end 09:45 --output results\qqq_baseline.json
```

The training command uses one symbol and one session. Features are spread,
best bid and ask sizes, size imbalance, and the most recent midpoint change.
The default target is the midpoint direction 10 best-bid/offer updates ahead,
with moves within half a cent (inclusive) labelled flat. The time window uses
the feed clock. Replay the session from its start to populate the book before
the chosen training window. The training step skips windows that touch a
locked, crossed or one-sided quote.

The experiment compares a majority-class baseline, logistic regression and
an eight-unit ReLU network. It uses chronological train, validation and test
partitions, removes labels that reach the next partition, and fits feature
scaling on training data. The JSON records split boundaries, class counts,
accuracy, macro-F1, confusion matrices and floating-point network weights.
Treat a single-session holdout as an exploratory run. Use unseen trading
sessions for a stronger test of model performance.

## Reproducing the interim report

The Appendix A listings come from [feature construction and time splits](src/itch_pipeline/dataset.py)
and the [confidence gate](run_cross_session.py). To reproduce the experiments,
install the optional dependencies and run the December batch above first.
Then run the following commands from the repository root.

```powershell
python run_batch.py
python run_cross_session.py
python experiments/2026-12-15/plot_results.py
```

The **13 December 2026** experiment trains on the first part of the
30 December 2019 QQQ sample and selects the gate threshold on a later
validation window from the same day. It then applies the fitted models and
the selected threshold to the 30 January 2020 sample. Both sessions cover
09:30:00 to 09:32:45 Eastern time.

The gate accepts an up or down prediction if the two highest class
probabilities differ by at least the selected threshold. On the January
sample it accepted 1,798 predictions (4.53% coverage), of which 468 were
correct (26.03% directional hit rate). These figures measure direction
predictions only. The experiment does not simulate order fills or returns.

The metrics and threshold sweep are written to
`results/2026-12-13/qqq-cross-session/`. The **15 December 2026** plotting
script reads those results and the January batch to generate Figures 1–3
in `results/2026-12-15/interim-figures/`. Market data and generated outputs
stay local.

## Implemented messages

| Type | Meaning | Effect on visible book |
| --- | --- | --- |
| `A` | Add Order | Adds displayed quantity |
| `F` | Add Order with MPID | Adds displayed quantity |
| `E` | Order Executed | Reduces displayed quantity |
| `C` | Order Executed with Price | Reduces displayed quantity |
| `X` | Order Cancel | Reduces displayed quantity |
| `D` | Order Delete | Removes the remaining order |
| `U` | Order Replace | Replaces reference, quantity and price |
| `P` | Trade | Parsed without mutating the visible book |

Other ITCH messages are preserved as unknown messages and safely skipped by
the current book implementation.

## Roadmap

- Validate reconstruction against a complete historical trading interval.
- Evaluate on multiple trading sessions and compare feature sets and horizons.
- Check whether the selected confidence threshold generalises to further sessions.
- Build a bit-exact INT8 Python reference.
- Reproduce inference in embedded C.
- Verify RTL against shared test vectors before deployment to an FPGA.

## Reference

Field layouts follow the official
[Nasdaq TotalView-ITCH 5.0 specification](https://www.nasdaqtrader.com/content/technicalsupport/specifications/dataproducts/NQTVITCHSpecification_5.0.pdf).

