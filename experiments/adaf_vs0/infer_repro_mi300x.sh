#!/bin/bash
# adaf_vs0 step 1 on MI300X: our merged inference code, upstream's model/settings (job 25643796), 24 hours.
# Env rocm_adaf_venv (torch 2.7.1+rocm6.3; upstream ran CUDA on H100), so expect ~1e-3 relative differences, not bit-identical.
#SBATCH --account=gpu-emc-ai
#SBATCH --qos=gpuwf
#SBATCH --partition=u1-mi300x
#SBATCH -J adaf_vs0_infer
#SBATCH -o /scratch3/NCEPDEV/da/Xin.C.Jin/my_data/adaf/adaf_vs0/logs/infer_mi300x_%j.out
#SBATCH -e /scratch3/NCEPDEV/da/Xin.C.Jin/my_data/adaf/adaf_vs0/logs/infer_mi300x_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:mi300x:1
#SBATCH --mem=96G
#SBATCH -t 00:45:00
set -euo pipefail
umask 027
REPO=/scratch3/NCEPDEV/da/Xin.C.Jin/git/adaf_rtma
UP=/scratch3/BMC/wrfruc/aschein/ADAF_RTMA
OUT=/scratch3/NCEPDEV/da/Xin.C.Jin/my_data/adaf/adaf_vs0/infer_mi300x_lowres_24482305_resume_25521854
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset PYTHONPATH
set +u; source /scratch3/NCEPDEV/da/Xin.C.Jin/miniconda/etc/profile.d/conda.sh; source /scratch3/NCEPDEV/da/Xin.C.Jin/miniconda/envs/rocm_adaf_venv/bin/activate; set -u
cd "$REPO"
echo "code: $(git -C "$REPO" rev-parse --short HEAD)  host: $(hostname)  start: $(date)"
t0=$(date +%s)
srun --nodes=1 --ntasks=1 --mpi=none python -u "$REPO/inference_parallel_ges_goes.py" \
    --config_filepath "$REPO/config/params_lowres_ges_goes.yaml" \
    --checkpoint_path "$UP/training_runs/lowres_24482305_resume_25521854/best_ckpt.tar" \
    --stats_path "$REPO/data_preparation_ges/stats_ges.csv" \
    --input_dir /scratch5/BMC/ai-datadepot/projects/aschein/ADAF_new/data_ges_goes_station_qc/test_data \
    --output_dir "$OUT" \
    --batch_size 8 --num_workers 3 --prefetch_factor 2 \
    --hold_out_obs False --hold_out_obs_ratio 0.0 --overwrite \
    --start_time 2023-01-02_02 --end_time 2023-01-03_01
echo "elapsed=$(( $(date +%s) - t0 ))s"
