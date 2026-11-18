# Architecture

## System boundary

The project is divided into a software market-data pipeline and a hardware-
oriented inference accelerator.

```mermaid
flowchart TD
    A[Historical Nasdaq ITCH file] --> B[ITCH parser]
    B --> C[Limit-order-book state]
    C --> D[Feature extraction and normalisation]
    D --> E[Fixed-size feature vector]
    E --> F[INT8 neural inference]
    F --> G[Confidence gate]
    G --> H[Trading action and aggressiveness]
    H --> I[Backtest and evaluation]
```

For the initial FPGA implementation, the programmable logic receives a
prepared feature vector. Raw ITCH decoding and order-book reconstruction are
outside the accelerator boundary.

## Verification strategy

Development follows one numeric definition across all implementations:

```mermaid
flowchart LR
    A[Floating-point Python] --> B[Quantised Python]
    B --> C[Embedded C]
    C --> D[RTL simulation]
    D --> E[FPGA hardware]
```

Quantised Python is the golden fixed-point reference. Shared input vectors and
intermediate layer outputs will be compared across Python, C and RTL. RTL work
begins only after the Python and C implementations agree exactly.

## Core scope

- Historical Nasdaq ITCH equity events
- Visible limit-order-book reconstruction
- Fixed-size market features and prediction labels
- Compact neural classification model
- Confidence-gated buy, hold and sell decisions
- INT8 Python reference and embedded C baseline
- RTL inference accelerator and implementation comparison

Options tick data and raw-feed parsing in programmable logic are stretch work;
the core project does not depend on either.

