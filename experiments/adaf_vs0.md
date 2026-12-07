This is an updated version of the model that just sync with the upstream I would like to make sure the model is working and reproduce a case of upstream is this doable 

# adaf_vs0: check the synced code reproduces upstream

Code: `main` at 7ce3329 (PR #5, merge of upstream into our fork).

## Reference case (upstream)

- Model: `/scratch3/BMC/wrfruc/aschein/ADAF_RTMA/training_runs/lowres_24482305_resume_25521854/best_ckpt.tar`
- Inference job 25643796 (upstream `inference_runs/25643796/`), 8,382 hourly files, about 5.9 h on 1 H100:
  - config `params_lowres_ges_goes_old_loss.yaml`, stats `data_preparation_ges/stats_ges.csv`
  - input `/scratch5/BMC/ai-datadepot/projects/aschein/ADAF_new/data_ges_goes_station_qc/test_data`
  - `--batch_size 8 --num_workers 3 --prefetch_factor 2 --hold_out_obs False --hold_out_obs_ratio 0.0`
  - output `/scratch5/BMC/ai-datadepot/projects/aschein/ADAF_new/inference_output/lowres_24482305_resume_25521854/`

## Plan

1. Inference reproduction (main test). Run our `inference_parallel_ges_goes.py` with the same checkpoint,
   stats, input and arguments, our config set to upstream's `old_loss` values (`hold_out_obs False`,
   ratio 0.0), for a short window (`--start_time 2023-01-02_02 --end_time 2023-01-03_01`, 24 files).
   1 H100, `gpu-emc-ai`, output under our own scratch directory.
2. Compare every output variable of each file with upstream's file of the same hour:
   max absolute difference, RMSE, and whether bit-identical. Expect identical or float-noise level.
3. Optional training smoke test: `train_ges_goes.py` for a few hundred steps from scratch with our
   `params_lowres_ges_goes.yaml`, to check the merged training loop (losses.csv, validation,
   ReduceLROnPlateau, best checkpoint) runs and the loss falls.

## Runs

Scripts in `experiments/adaf_vs0/`; outputs and logs in
`/scratch3/NCEPDEV/da/Xin.C.Jin/my_data/adaf/adaf_vs0/` (not world-readable).

| Step | Script | Job | Notes |
|---|---|---|---|
| 1 inference, 2023-01-02_02 to 2023-01-03_01 | `infer_repro_mi300x.sh` | 28344759 (FAILED: netCDF4 could not read the Blosc2 inputs, `HDF5_PLUGIN_PATH` unset; now set in the venv activate) → 28345530 (FAILED: with HDF5_PLUGIN_PATH set, h5py Blosc2 writes fail; fixed with a sitecustomize.py in the venv, `git/rocm_env/adaf_sitecustomize.py`) → **28345809** | 1 MI300X, env `rocm_adaf_venv`; our code and `params_lowres_ges_goes.yaml`, hold_out off on the CLI. (H100 version `infer_repro.sh`, job 28337061, cancelled before it ran) |
| 2 comparison | `compare.py OURS UPSTREAM` | (after 1) | per variable: identical files, max abs diff, RMSE |
| 3 training smoke test | `train_smoke_mi300x.sh` | 28344760 | 1 MI300X, env `rocm_adaf_venv`, 3 epochs, `--train_sample_fraction 0.02 --valid_max_files 48`. (H100 version `train_smoke.sh`, job 28337062, cancelled before it ran) |

Runs moved to MI300X (user, 2026-12-06). Env `rocm_adaf_venv` = venv on `rocm_orca` (torch 2.7.1+rocm6.3)
plus timm 1.0.27, h5py, hdf5plugin, h5netcdf, netCDF4, ruamel.yaml at the H100 env's versions
(`git/rocm_env/build_adaf.sh`). Upstream ran CUDA on H100, so step 2 expects agreement to about 1e-3
relative (as ORCA/Aardvark H100 vs MI300X), not bit-identical files.

Step 3 uses the default `warmup_iters 2000`, so the learning rate stays small in a run this short; it checks
that the loop runs end to end (losses.csv, validation, scheduler, checkpoints), not how well it trains.

## Results

### Steps 1-2: inference reproduces upstream (job 28345809, 2026-12-06)

24 files (2023-01-02_02 to 2023-01-03_01) in 284 s on 1 MI300X, compared with upstream job 25643796's files
for the same hours (`compare.py`, full table in `<adaf_vs0 dir>/compare_mi300x_vs_upstream.txt`):

| Variable | Identical files | Max abs diff | RMSE of diff | RMS of model increment (`output_residual`) | RMSE / increment |
|---|---|---|---|---|---|
| t (K) | 0/24 | 0.018 | 0.00076 | 0.51 | 0.15% |
| u10 (m/s) | 0/24 | 0.013 | 0.00046 | 0.61 | 0.08% |
| v10 (m/s) | 0/24 | 0.012 | 0.00047 | 0.61 | 0.08% |
| q (kg/kg) | 0/24 | 5.9e-6 | 4.4e-7 | 2.6e-4 | 0.17% |

- Inputs copied to the output (`obs_*`, `rtma_anl_*`) are bit-identical in all 24 files, so both runs read the
  same data the same way.
- Model outputs differ only at the 1e-3 relative level (of the analysis increment), the expected size for
  CUDA/H100 vs ROCm/MI300X with torch 2.7.1 (ORCA and Aardvark showed the same). Same variables and NaN pattern.
- **Conclusion: the merged code (main 7ce3329) reproduces upstream's inference with upstream's model.**

### Step 3: training smoke test (job 28355945, 2026-12-07)

Earlier tries failed in setup on MI300X, not in ADAF code: 28344760 ("Text file busy" on Triton's `ld.lld`
off Lustre; fixed by copying it to node-local `/tmp` via `TRITON_HIP_LLD_PATH`), 28355142 (the copy must be
named `ld.lld`). Job 28355945 COMPLETED in 16.6 min on 1 MI300X (12 CPUs), 3 epochs x 83 steps
(`--train_sample_fraction 0.02`, batch 2), validation on 48 files each epoch:

| Epoch | Train loss | Valid loss | Held-out metric | LR (warm-up) | Train time | Valid time |
|---|---|---|---|---|---|---|
| 1 | 0.001152 | 0.000850 | 0.003065 | 2.9e-5 | 401 s (incl. torch.compile) | 108 s |
| 2 | 0.000779 | 0.000851 | 0.003035 | 5.8e-5 | 98 s | 35 s |
| 3 | 0.000777 | 0.000834 | 0.003020 | 8.7e-5 | 96 s | 36 s |

- The merged training loop runs end to end: torch.compile, DDP (1 rank), `losses.csv`, validation every epoch,
  held-out metric, LR warm-up (7e-4 x step/2000), best and last checkpoints (`best_ckpt.tar`, `ckpt.tar`,
  614 MB each, same size as upstream's).
- Losses fall and the held-out metric improves every epoch, as expected this early in warm-up.
- Data loading is 78 of 96 s per epoch (1.16 s/step) with 5 workers on 12 CPUs, so a real MI300X run
  would want more CPUs/workers.

## Conclusion

The synced code (main 7ce3329) works: with upstream's model it reproduces upstream's inference to about 0.1%
of the analysis increment (CUDA/H100 vs ROCm/MI300X), and the merged training loop trains, validates and
checkpoints. Both run on MI300X with env `rocm_adaf_venv` (`git/rocm_env/build_adaf.sh`).
