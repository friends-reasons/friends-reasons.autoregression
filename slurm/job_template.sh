#!/bin/bash
# One array element fits and scores the ridge models of one (subject, window).
# Written by `invoke submit` from slurm/job_template.sh; the fields in braces are
# filled from the `slurm:` block of invoke.yaml.
#SBATCH --job-name=autoregression
#SBATCH --account={account}
#SBATCH --time={time}
#SBATCH --cpus-per-task={cpus}
#SBATCH --mem={mem}
#SBATCH --array=1-{n_jobs}
#SBATCH --output={log_dir}/%x_%A_%a.out

set -euo pipefail
cd {project_dir}
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

# Line N+1 of the job table (line 1 is the header) holds element N.
read -r SUBJECT WINDOW < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" {job_table})

uv run invoke run-statistics --subject "$SUBJECT" --window "$WINDOW"
uv run invoke run-scores --subject "$SUBJECT" --window "$WINDOW"
