import shutil
from nymeria.data_provider import NymeriaDataProvider
from pathlib import Path
from PIL import Image
import os
import torch
from tqdm import tqdm
import argparse
import shutil
import pandas as pd

import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as R
import numpy as np

from projectaria_tools.core.sensor_data import (
    ImageData,
    ImageDataRecord,
    TimeDomain,
    TimeQueryOptions,
)
from projectaria_tools.core.stream_id import StreamId

from nymeria.xsens_constants import XSensConstants
from wm_process import process_xsens

def extract_example(input_dir, output_dir, start_t, goal_t, goal_hand=None, fps=4, is_device_time=True, t_margin=5):
    input_dir = Path(input_dir)
    try:
        nymeria_dp = NymeriaDataProvider(sequence_rootdir=input_dir, load_wrist=False, load_observer=False)
    except RuntimeError as e:
        print(f"Error initializing NymeriaDataProvider: {e}")
        return 0
    
    skip_ns = int(1e9 / fps)
    
    if is_device_time:
        start_ns = nymeria_dp.recording_head.vrs_dp.convert_from_device_time_to_timecode_ns(int((start_t-t_margin) * 1e9))
        end_ns = nymeria_dp.recording_head.vrs_dp.convert_from_device_time_to_timecode_ns(int((goal_t+t_margin) * 1e9))
    else:
        start_ns = int((start_t-t_margin) * 1e9)
        end_ns = int((goal_t+t_margin) * 1e9)
    
    imgs_dir = os.path.join(output_dir, 'images')
    os.makedirs(imgs_dir, exist_ok=True)
    
    context_imgs_dir = os.path.join(output_dir, 'context_images')
    os.makedirs(context_imgs_dir, exist_ok=True)
    
    episode_info_pt = os.path.join(output_dir, 'ep_info.pt')

    context_parts = []
    context_xsens = []
    context_timestamps = [x for x in range(int(start_ns - 14 * (1/fps) * 1e9), start_ns, skip_ns)]
    for idx, context_ns in tqdm(enumerate(context_timestamps), total=len(context_timestamps)):
        context_img_path = os.path.join(context_imgs_dir, f'c{idx}.png')
        if not os.path.isfile(context_img_path):
            context_img_data, _, _ = nymeria_dp.recording_head.get_rgb_image(context_ns)
            context_img = Image.fromarray(context_img_data.to_numpy_array())
            context_img = context_img.rotate(270, expand=True)
            context_img = context_img.resize((280, 280), Image.Resampling.LANCZOS)
            context_img.save(context_img_path)

        data = nymeria_dp.get_synced_poses(context_ns, return_orientation=True)
        context_parts.append(torch.from_numpy(data["parts"]))
        context_xsens.append(torch.from_numpy(data["xsens"]))
    context_parts = torch.stack(context_parts)
    context_xsens = torch.stack(context_xsens)
    
    context_xsens_xyz, context_xsens_eulerxyz = process_xsens(context_xsens)

    all_parts = []
    all_xsens = []
    timestamps = [x for x in range(start_ns, end_ns+skip_ns, skip_ns)]
    for idx, curr_ns in tqdm(enumerate(timestamps), total=len(timestamps)):
        data = nymeria_dp.get_synced_poses(curr_ns, return_orientation=True)
        parts = data["parts"]
        xsens = data['xsens']
        
        all_parts.append(torch.from_numpy(parts))
        all_xsens.append(torch.from_numpy(xsens))
        
        img_path = os.path.join(imgs_dir, f'{idx}.png')
        if not os.path.isfile(img_path):
            img_data, _, _ = nymeria_dp.recording_head.get_rgb_image(curr_ns)
            img = Image.fromarray(img_data.to_numpy_array())
            img = img.rotate(270, expand=True)
            img = img.resize((280, 280), Image.Resampling.LANCZOS)
            img.save(img_path)
    
    all_parts = torch.stack(all_parts)    
    all_xsens = torch.stack(all_xsens)
    
    xsens_xyz, xsens_eulerxyz = process_xsens(all_xsens)
    
    episode_info = {
        'all_parts': all_parts,
        'xsens_xyz': xsens_xyz,
        'xsens_eulerxyz': xsens_eulerxyz,
        'context_parts': context_parts,
        'context_xsens_xyz': context_xsens_xyz,
        'context_xsens_eulerxyz': context_xsens_eulerxyz,
    }
    
    identity_tXYZ = nymeria_dp.body_dp.xsens_data[XSensConstants.k_tpose_part_tXYZ]
    identity_tXYZ = identity_tXYZ.reshape(XSensConstants.num_parts, 3)
    offsets = identity_tXYZ - identity_tXYZ[XSensConstants.kintree_parents]
    offsets[0] = np.zeros_like(offsets[0])
    episode_info['xsens_offsets'] = offsets
    
    if goal_hand is not None:
        hand_ix = XSensConstants.part_names.index(f"{goal_hand}_Hand")
        
        # Compute goal index based on goal_time and margin
        goal_idx = int(np.argmin(np.abs(np.array(timestamps) - (goal_t * 1e9))))
        goal_xyz = all_parts[goal_idx, hand_ix, 0, 4:] # (3,)
        episode_info['goal_xyz'] = goal_xyz

        # goal_xyz is the final hand position; plot distance from this position over time
        # all_parts: (T, J, 1, 7), hand_ix: int

        # Extract hand positions over time
        hand_xyz_over_time = all_parts[:, hand_ix, 0, 4:].cpu().numpy()  # shape (T, 3)
        goal_xyz_np = goal_xyz.cpu().numpy() if hasattr(goal_xyz, 'cpu') else np.array(goal_xyz)

        # Compute Euclidean distance from goal_xyz at each timestep
        distances = np.linalg.norm(hand_xyz_over_time - goal_xyz_np, axis=1)
        timesteps = np.arange(hand_xyz_over_time.shape[0])

        plt.figure(figsize=(8, 4))
        plt.plot(timesteps, distances, label='Distance to Goal')
        plt.xlabel('Timesteps')
        plt.ylabel('Distance from Goal Hand Position')
        plt.title(f'Hand ({goal_hand}) Distance from Goal Position Over Time')
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "hand_xyz_distance.png"))
        plt.close()
        
        # Also plot the hand orientation (rotation) distance to the goal over time
        # We'll use the quaternion part (all_parts[..., 0, :4]) and compute the geodesic distance

        # Extract hand quaternions over time (shape: (T, 4))
        hand_quat_over_time = all_parts[:, hand_ix, 0, :4].cpu().numpy()
        goal_quat = all_parts[goal_idx, hand_ix, 0, :4]
        goal_quat_np = goal_quat.cpu().numpy()
        episode_info['goal_quat'] = goal_quat_np

        # Compute geodesic (angular) distance in degrees between each quaternion and the goal quaternion
        # Use scipy Rotation for quaternion distance
        hand_rot = R.from_quat(hand_quat_over_time)
        goal_rot = R.from_quat(goal_quat_np)
        # goal_rot is a single rotation, so we broadcast
        # The geodesic distance is the angle of the relative rotation
        rel_rot = hand_rot.inv() * goal_rot
        rot_distances = rel_rot.magnitude() * (180.0 / np.pi)  # in degrees

        plt.figure(figsize=(8, 4))
        plt.plot(timesteps, rot_distances, label='Rotation Distance to Goal')
        plt.xlabel('Timesteps')
        plt.ylabel('Rotation Distance (deg)')
        plt.title(f'Hand ({goal_hand}) Rotation Distance from Goal Over Time')
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "hand_rot_distance.png"))
        plt.close()

    print("Saving episode")
    torch.save(episode_info, episode_info_pt)        

    return 1
    
    
def main(args):
    csv_path = args.csv_path
    raw_dir = args.raw_dir
    output_dir = args.output_dir
    fps = args.fps
    
    data_csv = pd.read_csv(csv_path)
    for idx, row in data_csv.iterrows():
        track = row['track']
        request_id = row['request_id']
        gaia_id = row['gaia_id']
        start_time = row['start_time']
        end_time = row['end_time']
        goal_hand = row['hand']
        action = row['action']
        description = row['description']
        
        extract_example(
            f"{raw_dir}/{track}",
            f"{output_dir}/{track}",
            start_time, end_time,
            goal_hand,
            fps=fps,
            is_device_time=False,
            t_margin=0
        )

    
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    
    parser.add_argument('--csv_path', type=str, default=None, help='csv path')
    parser.add_argument('--raw_dir', type=str, default=None, help='raw directory')
    parser.add_argument("--output_dir", type=str, default=None, help="output directory")
    parser.add_argument("--fps", type=int, default=4, help="fps to extract videos at")
    args = parser.parse_args()
    
    main(args)
