# Implementation plan

## 1. Market-data reference pipeline

- Parse a short ITCH interval and filter one security.
- Reconstruct and validate the best bid, best ask, spread and midpoint.
- Extend validation to a complete trading interval.
- Add multi-level depth only after top-of-book behaviour is trusted.

## 2. Dataset generation

- Define a fixed feature order and integer price representation.
- Generate reproducible training, validation and test partitions.
- Label buy, hold and sell using a documented event or time horizon.
- Record data provenance and prevent future information leaking into features.

## 3. Prediction and confidence gate

- Establish a simple statistical baseline.
- Train a compact multilayer perceptron suitable for integer arithmetic.
- Keep the confidence gate separate and auditable.
- Evaluate accuracy, class balance, latency, throughput and simulated trading
  behaviour.

## 4. Hardware-oriented reference

- Quantise weights and activations to INT8 with INT32 accumulators.
- Define scaling, rounding and saturation explicitly.
- Export weights and shared test vectors.
- Match embedded C to quantised Python exactly.

## 5. RTL and FPGA

- Implement fixed-size inference and the confidence gate in RTL.
- Compare intermediate and final outputs with the shared test vectors.
- Integrate through an AXI interface on a Zynq-class development board.
- Report latency, sustained throughput, resource use and power where practical.

