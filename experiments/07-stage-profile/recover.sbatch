#!/usr/bin/env bash
#SBATCH --job-name=mri-stage-profile-recover
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:45:00
#SBATCH --output=logs/stage-profile-recover-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Missing submission directory}"
: "${MRI_RUN_DIR:?Set MRI_RUN_DIR to the stage profile run directory}"
export MRI_WORK="${MRI_WORK:-/insomnia001/depts/edu/users/$USER}"
module load anaconda/2023.09
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${MRI_CONDA_ENV:-$MRI_WORK/envs/smolmri}"
export TMPDIR="$MRI_WORK/tmp"
mkdir -p "$TMPDIR"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

mkdir "$MRI_RUN_DIR/recovery"
exec > >(tee "$MRI_RUN_DIR/recovery/console.log") 2>&1
git rev-parse HEAD > "$MRI_RUN_DIR/recovery/base-commit.txt"
for name in $(git ls-files -- mri_vlm ':(glob)experiments/*/config.json' experiments/02-data-split/policy.json experiments/07-stage-profile/recover.sbatch); do
    mkdir -p "$MRI_RUN_DIR/recovery/source/$(dirname "$name")"
    cp "$name" "$MRI_RUN_DIR/recovery/source/$name"
done
python -u -m mri_vlm.experiments.stage_profile.recover --run-dir "$MRI_RUN_DIR"
