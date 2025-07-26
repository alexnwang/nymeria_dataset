#!/bin/bash
#SBATCH --job-name=nymeria
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=4
#SBATCH --time=24:00:00
#SBATCH --partition=learn
#SBATCH --qos=lowest
#SBATCH --account=fair_amaia_cw_video
#SBATCH --signal=B:CONT@60
#SBATCH --requeue
#SBATCH --output=/checkpoint/amaia/video/amirbar/logs/%A_%a.out
#SBATCH --error=/checkpoint/amaia/video/amirbar/logs/%A_%a.err
#SBATCH --array=0-1100
chmod a+x ~/.bashrc
PS1='$ '
source ~/.bashrc
conda activate /home/amirbar/miniforge3/envs/pymeria
folder_path="/checkpoint/amaia/video/data/nymeria_head_only"
echo ${SLURM_ARRAY_TASK_ID}
cd "/home/amirbar/projects/process"
mapfile -d '' folders < <(find "$folder_path" -mindepth 1 -maxdepth 1 -type d -print0)
ep="${folders[$SLURM_ARRAY_TASK_ID]}"
echo ${ep}
python wm_process.py --input_dir /checkpoint/amaia/video/data/nymeria_head_only --output_dir /checkpoint/amaia/video/data/nymeria_head_only_processed_4fps/ --ep ${ep}