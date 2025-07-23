import argparse
import os
import pandas as pd
from tqdm import tqdm


def insert_linebreaks(text, interval=100):
    result = ""
    last = 0
    while last < len(text):
        next_break = last + interval
        if next_break >= len(text):
            result += text[last:]
            break
        # Find nearest space before or after next_break
        space_before = text.rfind(' ', last, next_break)
        space_after = text.find(' ', next_break)
        if space_before != -1:
            split_at = space_before
        elif space_after != -1:
            split_at = space_after
        else:
            split_at = next_break
        result += text[last:split_at] + '\n'
        last = split_at + 1 if text[split_at:split_at+1] == ' ' else split_at
    return result

def main(args):
    data_dir = args.data_dir
    output_dir = args.output_dir
    
    track_list = os.listdir(data_dir)
    print(f"Found {len(track_list)} tracks in the narration directory.")
    for idx, track in enumerate(track_list):
        print(f"Processing track: {track} ({idx}/{len(track_list)})")
        video_file = os.path.join(data_dir, track, "Nymeria_v0.0_" + track + "_preview_rgb.mp4")
        atomic_action_file = os.path.join(data_dir, track, "narration", "atomic_action-aligned.csv")
        motion_narration_file = os.path.join(data_dir, track, "narration", "motion_narration-aligned.csv")
        
        atomic_action_output_dir = os.path.join(output_dir, track, "narration_vis", "atomic_action")
        motion_narration_output_dir = os.path.join(output_dir, track, "narration_vis", "motion_narration")

        if os.path.exists(atomic_action_file):
            os.makedirs(atomic_action_output_dir, exist_ok=True)
            atomic_action_data = pd.read_csv(atomic_action_file, delimiter=',', quotechar='"')
            tqdm_bar = tqdm(atomic_action_data.iterrows(), total=len(atomic_action_data), desc="Processing atomic actions")
            for i, row in tqdm_bar:
                start_idx = row['start_idx']
                end_idx = row['end_idx']
                atomic_action = row["Describe my atomic actions"]
                
                if not isinstance(atomic_action, str):
                    tqdm_bar.set_description(desc=f"Skipping non-string atomic action at index: {i}")
                    continue
                
                output_path = os.path.join(atomic_action_output_dir, f"{start_idx}_{end_idx}-{atomic_action[:16]}.mp4")
                if os.path.exists(output_path):
                    tqdm_bar.set_description(desc=f"Skipping existing index: {i}")
                    continue
                
                start_time = start_idx / 30  # assuming 30 fps
                duration = (end_idx - start_idx) / 30
                if duration <= 0.: # reset to 5s if negative
                    duration = 5.

                atomic_action = insert_linebreaks(atomic_action, 100).replace(",", "\,")

                # Create the ffmpeg command
                # print(f"Start_time: {start_idx}, Duration: {duration}, Atomic Action: {atomic_action}")
                cmd = (
                    f'ffmpeg -y -loglevel error -ss {start_time:.3f} -t {duration:.3f} -i "{video_file}" '
                    f'-vf "drawtext=text=\'{atomic_action}\':fontcolor=white:fontsize=24:box=1:boxcolor=black@0.5:boxborderw=5:x=10:y=10" '
                    f'-c:a copy -c:v libx264 -preset ultrafast -crf 23 "{output_path}"'
                )
                os.system(cmd)

        if os.path.exists(motion_narration_file):
            os.makedirs(motion_narration_output_dir, exist_ok=True)
            motion_narration_data = pd.read_csv(motion_narration_file, delimiter=',', quotechar='"')
            for i, row in tqdm(motion_narration_data.iterrows(), total=len(motion_narration_data), desc="Processing motion narrations"):
                start_idx = row['start_idx']
                end_idx = row['end_idx']
                motion_narration = row["description"]
                
                if not isinstance(atomic_action, str):
                    tqdm_bar.set_description(desc=f"Skipping non-string atomic action at index: {i}")
                    continue
                
                output_path = os.path.join(motion_narration_output_dir, f"{start_idx}_{end_idx}-{motion_narration[:16]}.mp4")
                if os.path.exists(output_path):
                    tqdm_bar.set_description(desc=f"Skipping existing index: {i}")
                    continue
                
                motion_narration = insert_linebreaks(motion_narration, 100).replace(",", "\,")
                start_time = start_idx / 30  # assuming 30 fps
                duration = (end_idx - start_idx) / 30
                if duration <= 0.: # reset to 5s if negative
                    duration = 5.

                # Create the ffmpeg command
                cmd = (
                    f'ffmpeg -y  -loglevel error -ss {start_time:.3f} -t {duration:.3f} -i "{video_file}" '
                    f'-vf "drawtext=text=\'{motion_narration}\':fontcolor=white:fontsize=24:box=1:boxcolor=black@0.5:boxborderw=5:x=10:y=10" '
                    f'-c:a copy -c:v libx264 -preset ultrafast -crf 23 "{output_path}"'
                )
                os.system(cmd)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Split narrations into video segments with text overlay")
    parser.add_argument("--data_dir", type=str, default="/home/alexnwang/nymeria_download", help="Directory containing narration CSV files")
    parser.add_argument("--output_dir", type=str, default="/home/alexnwang/nymeria_dataset/processed_data", help="Directory to save the split narration videos")
    args = parser.parse_args()
    
    main(args)