# MEC caching optimization

Reproducibility materials for *Multi-Objective Optimization and Heuristics for Multimedia Caching and Delivery in MEC-Enabled 5G Networks*, by Rodrigo A. C. da Silva, Carlo Kleber da S. Rodrigues, and Vladimir Rocha.

## Contents
- `etapa1_mec/campaign/`: heuristic implementations, topology and demand generation, raw JSONL and consolidated CSV (720 calls, 360 paired inputs).
- `etapa1_mec/ilp/` and `etapa1_mec/ilp_raw/`: ILP scripts and original records (45 unique instances, 48 including reruns).
- `etapa2_mec/`: complementary sequential benchmark (48 calls).
- `etapa3_mec/`: archived statistical summaries and initial figures.
- `figures/`: final plotting script, summaries and manuscript figures.
- `verification/`: record audit and replay comparison reports.

The numerical campaigns use reconstructed implementations, not a replay of the historical experiments. Archived results are preserved. Individual placement and delivery matrices are not archived.

## Setup and audit
From the repository root, using Python 3:

```sh
python -m pip install -r requirements.txt
python etapa1_mec/audit.py
python figures/generate_figures.py .
```

## Replay
Run in a separate working directory to avoid overwriting original records:

```sh
mkdir -p replay/main replay/benchmark replay/ilp
(cd replay/main && python ../../etapa1_mec/campaign/campaign.py 20261301 20261311)
(cd replay/benchmark && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python ../../etapa2_mec/benchmark_min.py)
(cd replay/ilp && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python ../../etapa1_mec/ilp/block4.py 20261310)
```

The ILP priority comparisons use five seconds per optimization stage. The original time limit for the 15 exploratory instances was not retained. Solver certification and measured runtimes may vary across executions. The recorded replay comparison verifies the 720 main and 48 complementary heuristic calls, not exact runtimes or all ILP runs. The archived audit is not a substitute for inspecting every decision matrix.

## License and citation
The software is distributed under the MIT license (see `LICENSE`). Cite the manuscript and acknowledge the original contributors. The license applies to software; third-party material remains subject to its respective terms.
