# Target sampling in 7.1.4 loudspeaker height adjustment

Companion analysis for *How target sampling affects the comparison of two loudspeaker height adjustment rules in 7.1.4 arrays*. These are simulations and secondary analyses of public acoustic responses. No participant listening responses or prototype measurements are included.

## Quick check

Tested with Python 3.12.14. From this directory in a fresh virtual environment:

```sh
python -m pip install -r requirements.txt
python verify.py
```

Use a separate copy for regeneration because scripts overwrite outputs. For headless execution set MPLBACKEND=Agg and OPENBLAS_NUM_THREADS=1. Run scripts with Python, in order, from this directory except where specified.

1. geometry.py writes directions.csv for the initial directional grid. study.py generates summary.csv and factorial.csv plus intermediate NPZs. hull_check.py compares triangulations. sensitivity.py is an auxiliary check.
2. move.py generates move.csv (seed 714). Run move.py again from inside validation/ using its copy (71401). report.py generates threshold.csv. Angles are degrees, distances metres. Action 0 leaves the array unchanged, 1–4 raise U0–U3 respectively by 0.20 m. The choice column uses the coarse search and best uses the evaluation grid.
3. With both move files available, run phase9.py, robustness.py, paircheck.py, decision.py and holdout.py. Some analyses print summaries to standard output. The last two regenerate the headerless CSVs below. No external recordings are needed for these steps.
4. Optional acoustic replication requires the original SOFA files below. Run stage2.py and held.py from this directory and their copies from inside validation/. Run python validation/test.py from the root, then python test.py from inside validation/. From the root run summary2.py, review2.py, subgroup.py and physical.py. audit8.py provides additional grid checks.
5. Run verify.py again to check the main counts. Minor floating-point differences may occur between numerical libraries.

## Headerless data

- decision.csv contains 256 rows (714 then 71401, 128 each). Each decoder block (VBAP then first-order Ambisonics) contains five columns: fraction of six pairs reversing order, 8-azimuth disagreement fraction and mean excess error, then 48-azimuth disagreement fraction and mean excess error. Errors are in degrees. The reference uses 720 azimuths at each of four elevations.
- holdout.csv has 128 rows (71402, offset seed 721). Each decoder block contains disagreement count out of 18 offsets and mean excess error in degrees for 8 azimuths, then the same for 48. Each mean includes zero losses.
- matched.csv in each directory contains five mean errors (degrees) in action order 0–4 for each of 128 layouts evaluated on 32 targets.
- Other CSVs have headers. binaural.csv and held.csv contain derived cue errors, with nh denoting the source database identifier. Repeated observations from one layout are dependent.

## Original inputs and attribution

Raw SOFA recordings are excluded. Obtain them from the providers and retain their attribution and usage conditions.

- Acoustics Research Institute, Austrian Academy of Sciences, [ARI HRTF database](https://sofacoustics.org/data/database/ari/), [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). Place hrtf_nhN.sofa in inputs/ari/ for N = 2, 4, 5, 8, 10, 11, 12, 13, 14, 15, 16, 17. The CSVs summarize simulated binaural cue errors using these HRTFs.
- TU Ilmenau, [TUIL-AR-GRID-M-HL_23](https://sofacoustics.org/data/database/tu-ilmenau%20(rooms)/), [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Place HL01W_-0.25X_0.0Y.sofa, HL01W_0.0X_0.0Y.sofa and HL01W_0.25X_0.0Y.sofa in inputs/room/. physical.py computes spectral changes using receiver index 6.

The source data licences belong to their providers. No licence for third-party recordings is granted by this archive.
