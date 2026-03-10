#! /bin/bash
#SBATCH --job-name=mmada-rf
#SBATCH --nodes=1
#SBATCH --ntasks=1

#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:1

#SBATCH --account=torch_pr_63_tandon_advanced

#SBATCH --mail-user=zz5070@nyu.edu
#SBATCH --mail-type=ALL

#SBATCH --error=/scratch/zz5070/MMaDA/logs/mmada-%j.err
#SBATCH --output=/scratch/zz5070/MMaDA/logs/mmada-%j.out

set -euo pipefail

if [ -n "${SLURM_JOB_GPUS:-}" ]; then
  export CUDA_VISIBLE_DEVICES="$SLURM_JOB_GPUS"
else
  gpu_idx=$(scontrol show job "$SLURM_JOB_ID" 2>/dev/null | sed -n 's/.*IDX:\([0-9]*\).*/\1/p' | head -1)
  if [ -n "$gpu_idx" ]; then
    export CUDA_VISIBLE_DEVICES="$gpu_idx"
  fi
fi
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-not set}"

CONDA_SH="${CONDA_SH:-/scratch/zz5070/miniconda3/etc/profile.d/conda.sh}"
if [ -f "$CONDA_SH" ]; then
  source "$CONDA_SH"
  conda activate VLM || { echo "ERROR: conda activate VLM failed"; exit 1; }
else
  echo "ERROR: conda.sh not found, please set CONDA_SH"
  exit 1
fi
export PATH="$CONDA_PREFIX/bin:$PATH"

cd /scratch/zz5070/MMaDA
mkdir -p logs

CONFIG_NAME=${1:-mmada_pretraining_stage1_llada_instruct_rectified_flow}
CONFIG_PATH="./configs/${CONFIG_NAME}.yaml"

TRAIN_SCRIPT=${TRAIN_SCRIPT:-training/train_mmada.py}
PRECISION=${PRECISION:-bf16}

echo "Train script: $TRAIN_SCRIPT"
echo "Config: $CONFIG_PATH"
echo "Precision: $PRECISION"

accelerate launch \
  --num_processes 1 \
  --mixed_precision "$PRECISION" \
  "$TRAIN_SCRIPT" config="$CONFIG_PATH" 2>&1 | tee "logs/${CONFIG_NAME}.log"