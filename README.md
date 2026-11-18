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
- standard-library unit tests for decoding and book consistency.

Feature extraction, prediction labels, neural models, fixed-point inference,
embedded C and RTL will be added incrementally.

## Architecture

```mermaid
flowchart LR
    A[Historical ITCH data] --> B[Binary parser]
    B --> C[Order-book reconstruction]
    C --> D[Feature extraction]
    D --> E[Neural inference]
    E --> F[Confidence gate]
    F --> G[Buy / hold / sell action]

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
├── data/                   Instructions for local market data
├── embedded/               Future fixed-point C implementation
├── rtl/                    Future FPGA RTL and testbenches
├── test_vectors/           Shared Python/C/RTL verification vectors
└── .github/workflows/      Continuous integration
```

## Requirements

- Python 3.11 or newer
- No runtime third-party packages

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
- Add top-of-book and multi-level feature generation.
- Define event-based prediction labels and a baseline classifier.
- Add the compact neural model and confidence gate.
- Build a bit-exact INT8 Python reference.
- Reproduce inference in embedded C.
- Verify RTL against shared test vectors before deployment to an FPGA.

## Reference

Field layouts follow the official
[Nasdaq TotalView-ITCH 5.0 specification](https://www.nasdaqtrader.com/content/technicalsupport/specifications/dataproducts/NQTVITCHSpecification_5.0.pdf).

