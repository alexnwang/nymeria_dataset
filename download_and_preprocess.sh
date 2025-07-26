#!/bin/bash
#SBATCH --job-name=nymeria
#SBATCH --output=logs/wham_%A_%a.out
#SBATCH --error=logs/wham_%A_%a.err
#SBATCH --array=0-0
#SBATCH --time=48:00:00
#SBATCH --mem=60G
#SBATCH --cpus-per-task=10
#SBATCH --gres=gpu:1
#SBATCH --partition=dev

json_file="/private/home/amirbar/projects/wm_nymeria_dataset/Nymeria_download_urls.json"
target_folder="/checkpoint/amirbar/nymeria_head_only_processed_4fps_smpl_280/"
readarray -t sequence_keys < <(jq -r '.sequences | keys[]' "$json_file")
filtered_keys=()

# Loop through each key
for key in "${sequence_keys[@]}"; do
    # Check if a directory with the same name exists in target_folder
    if [ ! -d "$target_folder/$key" ]; then
        filtered_keys+=("$key")
        continue
    fi

    # Check if ep_info.pt exists in the directory
    if [ ! -f "$target_folder/$key/ep_info.pt" ]; then
        filtered_keys+=("$key")
        continue
    fi

    # Check if the images folder exists and is not empty
    if [ ! -d "$target_folder/$key/images" ] || [ -z "$(ls -A "$target_folder/$key/images" 2>/dev/null)" ]; then
        filtered_keys+=("$key")
        continue
    fi
done
echo "Remaining keys: ${#filtered_keys[@]}"
echo ${filtered_keys}
for item in "${filtered_keys[@]}"; do
    echo "$item"
done

ep=${filtered_keys[$SLURM_ARRAY_TASK_ID]}
echo "downloading key: ${ep}"
cd "/private/home/amirbar/projects/wm_nymeria_dataset"
chmod a+x ~/.bashrc
PS1='$ '
source ~/.bashrc
echo ${SLURM_ARRAY_TASK_ID}
/private/home/amirbar/miniforge3/envs/pymeria/bin/python download.py -i Nymeria_download_urls.json -o /checkpoint/amirbar/nymeria_head_only -n ${ep}
echo "preprocessing key: ${ep}"
/private/home/amirbar/miniforge3/envs/pymeria/bin/python wm_process.py --input_dir /checkpoint/amirbar/nymeria_head_only/ --output_dir ${target_folder} --ep ${ep}