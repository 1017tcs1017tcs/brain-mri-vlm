#!/usr/bin/env bash
#SBATCH --job-name=smolmri-image-size-archive
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=00:10:00
#SBATCH --output=logs/image-size-archive-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Missing submission directory}"
: "${MRI_RUN_DIR:?Set MRI_RUN_DIR to the image-size comparison run directory}"
gpu_job="$(basename "$MRI_RUN_DIR")"
[[ "$gpu_job" =~ ^[0-9]+$ ]] || { echo 'Expected a numeric GPU job directory'; exit 1; }
sacct -j "$gpu_job" --parsable2 \
    --format=JobIDRaw,JobName,Partition,State,ExitCode,Elapsed,Start,End,NodeList,AllocCPUS,ReqMem,AllocTRES,MaxRSS \
    > "$MRI_RUN_DIR/slurm-accounting.tsv"
cp "logs/image-size-$gpu_job.out" "$MRI_RUN_DIR/slurm-output.log"
