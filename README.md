# Aggregate replication files

## Scope

This archive reconstructs the 40 Z3 contrasts and paired bootstrap intervals in tables/intervals.csv and redraws manuscript Figures 1–4. Figures 1–3 use the aggregate Z and Z2 tables. Figure 4 uses the Z3 interval and vote-stratum tables. This is an aggregate check. It does not rerun the language models, the power-flow solver, model fitting or the original blind scoring.

## Run

Use Python 3.13.9 and the versions in requirements.txt. The archive was tested with NumPy 2.5.5. The original experiment records identify NumPy 2.5.4 for Z and Z3. With dependencies installed, the following commands run offline from this directory. Use a writable copy and leave Python assertions enabled.

    python -B check_aggregates.py
    python -B make_figures.py
    python -B figure4.py

The first command checks the point estimate and both percentile bounds for all 40 contrasts at absolute tolerance 1e-9 percentage points and checks the vote-stratum totals. The other commands write four SVG figures to this directory and a PNG preview for Figure 4. Matplotlib versions and system fonts may affect file hashes.

## Inputs and interpretation

- tables/risk_counts.npz contains ordered pair-level counts grouped by positive score. Each numeric array is indexed by pair, score in descending order, and two counts (answered revisions and errors). The 384 paired rows are in 24 consecutive blocks of 16. Pair order is shared across models and rules. These grouped counts retain within-block structure. They should be treated as research data.
- Each resample retains 10,368 expected answers per model. Boundary ties are weighted proportionally. Using seed 20261219 the script first draws 10,000 within-block resamples and then 10,000 whole-block resamples from the same random stream. The percentile endpoints use zero-based ranks 249 and 9749.
- tables/intervals.csv reports percentage points. The prespecified comparison is the equal-weight model mean for C17 minus Max-support at 75% revision coverage under within-block resampling. Other contrasts include secondary, sensitivity and post hoc analyses.
- tables/vote_strata.csv contains expected net violations avoided on issued schedules, both inside and outside selection. tables/arm_shift.csv covers the confirmation and revision splits across stages.
- tables/Z, tables/Z2 and tables/Z3 contain selected aggregate tables. File names in the supplement that describe historical manifests document the audit trail. The archive omits private locks, raw notices, response logs, item-level keys and review forms.
- The SHA256SUMS.txt manifest covers all distributed files apart from itself. It excludes generated figures. No model downloads or external services are needed after installation.
