import numpy as np
import pandas as pd
import glob
from pathlib import Path
import os
import torch
import argparse
import tqdm

from nymeria.recording_data_provider import create_recording_data_provider

from projectaria_tools.core.sensor_data import (
    ImageData,
    ImageDataRecord,
    TimeDomain,
    TimeQueryOptions,
)
from projectaria_tools.core.stream_id import StreamId


def main(args):
    root_dir = args.root_dir
    recording_list = glob.glob(f"{root_dir}/*" + os.path.sep)
    
    save_dir = root_dir if (not hasattr(args, 'save_dir') or not args.save_dir) else args.save_dir
    
    # root_dir = "/home/alexnwang/nymeria_download"
    # recording_list = glob.glob(f"{root_dir}/*" + os.path.sep)
    # save_dir = "/home/alexnwang/nymeria_dataset/processed_data"
    for recording in tqdm.tqdm(recording_list, desc="Processing recordings", total=len(recording_list)):
        stream_id = recording.split('/')[-2]
        
        # make directory
        os.makedirs(f"{save_dir}/{recording.split('/')[-2]}", exist_ok=True)

        recording_head = create_recording_data_provider(Path(f"{recording}/recording_head"))
        timestamp_ns = recording_head.vrs_dp.get_timestamps_ns(stream_id=StreamId("214-1"), time_domain=TimeDomain.DEVICE_TIME)
        
        # device_time = []
        # for t in timestamp_ns:
        #     device_time.append(recording_head.vrs_dp.convert_from_timecode_to_device_time_ns(int(t)))
        device_time = np.array(timestamp_ns)

        os.makedirs(f"{save_dir}/{recording.split('/')[-2]}/narration", exist_ok=True)
        # motion_narration
        if os.path.exists(f"{recording}/narration/motion_narration.csv"):
            motion_narration = pd.read_csv(f"{recording}/narration/motion_narration.csv", delimiter=',', quotechar='"')

            motion_narration['start_idx'] = motion_narration['start_time'].apply(lambda x: np.argmin(np.abs(device_time - x * 1e9)))
            motion_narration['end_idx'] = motion_narration['end_time'].apply(lambda x: np.argmin(np.abs(device_time - x * 1e9)))

            new_filename = f"{save_dir}/{recording.split('/')[-2]}/narration/motion_narration-aligned.csv"
            new_df = motion_narration[['start_idx', 'end_idx', 'Describe my focus attention', "Describe my body posture", "Describe my hands/arms motion"]]
            
            new_df["description"] = (
                new_df["Describe my focus attention"].fillna("").astype(str).str.strip() + " "
                + new_df["Describe my body posture"].fillna("").astype(str).str.strip() + " "
                + new_df["Describe my hands/arms motion"].fillna("").astype(str).str.strip()
            ).str.strip()
            new_df = new_df[["start_idx", "end_idx", "description"]]

            new_df.to_csv(new_filename, index=False)

        # activity_summarization
        if os.path.exists(f"{recording}/narration/activity_summarization.csv"):
            activity_summarization = pd.read_csv(f"{recording}/narration/activity_summarization.csv", delimiter=',', quotechar='"')

            activity_summarization['start_idx'] = activity_summarization['start_time'].apply(lambda x: np.argmin(np.abs(device_time - x * 1e9)))
            activity_summarization['end_idx'] = activity_summarization['end_time'].apply(lambda x: np.argmin(np.abs(device_time - x * 1e9)))

            new_filename = f"{save_dir}/{recording.split('/')[-2]}/narration/activity_summarization-aligned.csv"
            new_df = activity_summarization[['start_idx', 'end_idx', 'Describe my activity']]

            new_df.to_csv(new_filename, index=False)

        # atomic_action
        if os.path.exists(f"{recording}/narration/atomic_action.csv"):
            atomic_action = pd.read_csv(f"{recording}/narration/atomic_action.csv", delimiter=',', quotechar='"')

            atomic_action['start_idx'] = atomic_action['start_time'].apply(lambda x: np.argmin(np.abs(device_time - x * 1e9)))
            atomic_action['end_idx'] = atomic_action['end_time'].apply(lambda x: np.argmin(np.abs(device_time - x * 1e9)))

            new_filename = f"{save_dir}/{recording.split('/')[-2]}/narration/atomic_action-aligned.csv"
            new_df = atomic_action[['start_idx', 'end_idx', 'Describe my atomic actions']]

            new_df.to_csv(new_filename, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Align narrations to video frames")
    
    parser.add_argument("--root_dir", type=str, default="/home/alexnwang/nymeria_download", help="Root directory containing recordings")
    
    args = parser.parse_args()
    main(args)