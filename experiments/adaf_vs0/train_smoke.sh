#!/bin/bash -l
# adaf_vs0 step 3: short training run of the merged train_ges_goes.py (1 H100, 3 tiny epochs).
#SBATCH --account=gpu-emc-ai
#SBATCH --qos=gpu
#SBATCH --partition=u1-h100
#SBATCH -J adaf_vs0_train
#SBATCH -o /scratch3/NCEPDEV/da/Xin.C.Jin/my_data/adaf/adaf_vs0/logs/train_%j.out
#SBATCH -e /scratch3/NCEPDEV/da/Xin.C.Jin/my_data/adaf/adaf_vs0/logs/train_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --gres=gpu:1
#SBATCH --mem=160G
#SBATCH -t 01:00:00
set -eo pipefail
umask 027
REPO=/scratch3/NCEPDEV/da/Xin.C.Jin/git/adaf_rtma
RUN=/scratch3/NCEPDEV/da/Xin.C.Jin/my_data/adaf/adaf_vs0/train_smoke
mkdir -p "$RUN"
cd "$REPO"
module load python
source /scratch3/NCEPDEV/da/Xin.C.Jin/miniconda/etc/profile.d/conda.sh
conda activate test_adaf_rtma
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TORCHINDUCTOR_COMPILE_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TORCH_NCCL_ASYNC_ERROR_HANDLING=1
PYTHON="$(command -v python)"; ENV_BIN="$(dirname "$PYTHON")"
export MASTER_ADDR=$(hostname) MASTER_PORT=$((10000 + SLURM_JOB_ID % 20000))
# ptxas on node-local disk (ETXTBSY off Lustre with concurrent compile workers)
export TRITON_PTXAS_PATH=/tmp/ptxas_${SLURM_JOB_ID} TRITON_PTXAS_BLACKWELL_PATH=/tmp/ptxas_${SLURM_JOB_ID}
export TRITON_CACHE_DIR=/tmp/triton_cache_${SLURM_JOB_ID} TORCHINDUCTOR_CACHE_DIR=/tmp/inductor_cache_${SLURM_JOB_ID}
cp -f "$ENV_BIN/ptxas" "$TRITON_PTXAS_PATH" && chmod 755 "$TRITON_PTXAS_PATH"
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"
trap 'rm -rf "$TRITON_PTXAS_PATH" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"' EXIT
echo "code: $(git rev-parse --short HEAD)  host: $(hostname)  start: $(date)"
t0=$(date +%s)
srun --ntasks-per-node=1 --mpi=none --gres=gpu:1 "$PYTHON" -m torch.distributed.run \
    --nnodes=1 --nproc_per_node=1 --rdzv_backend=c10d --rdzv_endpoint="$MASTER_ADDR:$MASTER_PORT" \
    --rdzv_id="$SLURM_JOB_ID" "$REPO/train_ges_goes.py" \
    --config_filepath ./config/params_lowres_ges_goes.yaml \
    --max_epochs 3 --valid_frequency 1 --train_sample_fraction 0.02 --valid_max_files 48 \
    --target analysis_obs \
    --checkpoint_path "$RUN/ckpt.tar" --best_checkpoint_path "$RUN/best_ckpt.tar"
echo "runTime=$(( $(date +%s) - t0 ))s"
