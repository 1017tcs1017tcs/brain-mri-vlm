#!/usr/bin/env bash
#SBATCH --job-name=smolmri-baseline-benchmark-archive
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:45:00
#SBATCH --output=logs/baseline-benchmark-archive-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Missing submission directory}"
: "${MRI_RUN_DIR:?Set MRI_RUN_DIR to the baseline benchmark run directory}"
gpu_job="$(basename "$MRI_RUN_DIR")"
[[ "$gpu_job" =~ ^[0-9]+$ ]] || { echo 'Expected a numeric GPU job directory'; exit 1; }
sacct -j "$gpu_job" --parsable2 \
    --format=JobIDRaw,JobName,Partition,State,ExitCode,Elapsed,Start,End,NodeList,AllocCPUS,ReqMem,AllocTRES,MaxRSS \
    > "$MRI_RUN_DIR/slurm-accounting.tsv"
cp "logs/baseline-benchmark-$gpu_job.out" "$MRI_RUN_DIR/slurm-output.log"
