#!/usr/bin/env bash
#SBATCH --job-name=smolmri-stage-profile-recover
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:45:00
#SBATCH --output=logs/stage-profile-recovery-%j.out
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
for name in scripts/*.py tests/*.py configs/*.json cluster/recover_stage_profile.sbatch requirements-cluster.txt; do
    mkdir -p "$MRI_RUN_DIR/recovery/source/$(dirname "$name")"
    cp "$name" "$MRI_RUN_DIR/recovery/source/$name"
done
python -m unittest discover -s tests -v 2>&1 | tee "$MRI_RUN_DIR/recovery/tests.txt"
python -u scripts/recover_stage_profile.py --run-dir "$MRI_RUN_DIR"
