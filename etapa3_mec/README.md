# Stage 3 — Consolidated experimental evaluation (2026-12-16)
No new optimization or heuristic runs. Inputs: verified Stage 1 campaign and ILP CSVs, Stage 2 benchmark CSV. Run `python consolidate.py /path/to/parent/containing/etapa1_mec/and/etapa2_mec` to reproduce tables and plots. Python dependencies: pandas, numpy, scipy, matplotlib.

- Main performance analysis: 3600 s planning window, 168 jointly feasible pairs out of 180. All 600 s results remain in scenario_summary.csv and feasibility summaries. Across both windows: 280 jointly feasible pairs out of 360; DEPO 338/360, GRASP 281/360; DEPO weakly dominates GRASP in delay and traffic in 261/280 paired solutions (tolerance 1e-8 in recorded units).
- Benefits: GRASP minus DEPO for delay and traffic; DEPO minus GRASP for local hit rate. Positive favors DEPO. Individual two-sided 95% Student t CIs on paired differences, conditional on joint feasibility, exploratory, no multiplicity correction. No CI for fewer than two pairs. Percent reductions use ratio of paired means; undefined for zero baseline. No imputation for failed runs.
- ILP: all 45 documented scenarios retained in Stage 1; 19 stage-1 status 0, including 2 with both stages status 0. Fig. 4 uses the 30 selected reference instances (three configurations, ten seeds), 16 with first-stage certification; none with both stages certified. The displayed gap is 100*(heuristic delay / solver lower bound - 1), not a certified exact gap in time-limited cases. Selection is exploratory and does not establish general near-optimality. No claim of proximity to optimal traffic.
- Timing: all three calls per configuration, including failed calls; one timing per seed, no environment isolation guarantee. Do not compare these directly with concurrently measured ILP or campaign timings. DEPO slower in three of four benchmark cells. Alpha sensitivity descriptive only.

## Proposed English figure captions
Fig. 4. Upper bounds on the relative delay gap for GRASP and DEPO in three selected configurations of Topology 1 (3600 s; ten instances each). Symbols denote individual instances and horizontal lines denote their means. Only the primary objective is assessed.

Fig. 5. Paired mean reduction in transmission delay (GRASP minus DEPO) for a planning window of 3600 s. Error bars show individual 95% t confidence intervals. Each point represents ten jointly feasible pairs unless annotated otherwise. No pairs exist for Topology 2, Zipf 1, demand 1000; the corresponding point is omitted. Positive values favor DEPO.

Fig. 6. Paired mean traffic reduction (GRASP minus DEPO) and local hit-rate gain (DEPO minus GRASP), in Gbit and percentage points, respectively, for a planning window of 3600 s. Error bars show individual 95% t confidence intervals. Each point represents ten jointly feasible pairs unless annotated otherwise. No pairs exist for Topology 2, Zipf 1, demand 1000; the corresponding points are omitted. Positive values favor DEPO.

Fig. 7. Feasible-solution rates (90 instances per topology/window/algorithm) and median sequential heuristic runtimes (three calls per topology/demand/algorithm, Zipf 1, 3600 s; GRASP alpha 0.2). Runtime medians include unsuccessful calls. Timing results are descriptive.

## Limits
New reconstructed algorithms are not exact reproductions of historical code. Planning windows were assumed. Stage 1 records lack individual placement/assignment matrices; the archived solutions have not been independently replayed in Stage 3. No new experiments, no manuscript edits. Figures 4–7 replace the former numerical-evaluation figures only after manuscript revision and final scientific audit.
