import concurrent
import json
import shutil

import click
from projectaria_tools.core.sensor_data import TimeDomain
from download import get_groups
from nymeria.data_provider import NymeriaDataProvider
from pathlib import Path
from PIL import Image
import os
import torch
from tqdm import tqdm
import argparse
import shutil

from nymeria.download_utils import DownloadManager
from nymeria.xsens_constants import XSensConstants


def quat_to_euler(
    w: torch.Tensor,
    x: torch.Tensor, 
    y: torch.Tensor, 
    z: torch.Tensor, 
):
    """
    Convert a quaternion into euler angles (roll, pitch, yaw)
    roll is rotation around x in radians (counterclockwise)
    pitch is rotation around y in radians (counterclockwise)
    yaw is rotation around z in radians (counterclockwise)
    """
    t0 = +2.0 * (w * x + y * z)
    t1 = +1.0 - 2.0 * (x * x + y * y)
    roll_x = torch.arctan2(t0, t1)

    t2 = +2.0 * (w * y - z * x)
    t2 = torch.clamp(t2, -1.0, 1.0)
    pitch_y = torch.asin(t2)

    t3 = +2.0 * (w * z + x * y)
    t4 = +1.0 - 2.0 * (y * y + z * z)
    yaw_z = torch.arctan2(t3, t4)
    
    euler_xyz = torch.stack((roll_x, pitch_y, yaw_z), dim=1)

    return euler_xyz


def process_xsens(all_xsens):
    all_xsens = all_xsens[:, :, 0, :]

    xsens_xyz = all_xsens[:, :, 4:]
    T, J = all_xsens.shape[:2]
    all_xsens_process = all_xsens.flatten(0, 1) 
    xsens_eulerxyz = quat_to_euler(all_xsens_process[:, 0], all_xsens_process[:, 1], all_xsens_process[:, 2], all_xsens_process[:, 3])
    xsens_eulerxyz = xsens_eulerxyz.unflatten(0, (T, J))
    
    return xsens_xyz, xsens_eulerxyz


def extract_data(input_dir, output_dir, fps=4, visibility_thresh_sec=4, save_images=False):
    input_dir = Path(input_dir)
    try:
        nymeria_dp = NymeriaDataProvider(sequence_rootdir=input_dir, load_wrist=False, load_observer=False)
    except RuntimeError as e:
        print(f"Error initializing NymeriaDataProvider: {e}")
        return 0
    
    skip_ns = int(1e9 / fps)
    start_ns, end_ns = nymeria_dp._NymeriaDataProvider__get_timespan_ns()
    
    if save_images:
        imgs_dir = os.path.join(output_dir, 'images')
        os.makedirs(imgs_dir, exist_ok=True)
    
    imgs = os.listdir(imgs_dir)
    imgs = [img for img in imgs if '.png' in img]
    
    episode_info_pt = os.path.join(output_dir, 'ep_info.pt')
    
    all_parts = []
    all_xsens = []
    
    iterations = max(0, (end_ns - start_ns) // skip_ns) + 1

    if (len(imgs) == iterations and save_images) or not save_images:
        if os.path.isfile(episode_info_pt):
            episode_info = torch.load(episode_info_pt)
            
            required_keys = ['all_parts', 'xsens_xyz', 'xsens_eulerxyz', 'image_projection_matrix']
            if all(key in episode_info for key in required_keys):
                if all(len(episode_info[key]) == iterations for key in required_keys):
                    print('Generated Already!')
                    return

    for idx, curr_ns in tqdm(enumerate(range(start_ns, end_ns, skip_ns)), total=iterations):
        data = nymeria_dp.get_synced_poses(curr_ns, return_orientation=True)
        parts = data["parts"]
        xsens = data['xsens']
        
        all_parts.append(torch.from_numpy(parts))
        all_xsens.append(torch.from_numpy(xsens))
        
        img_path = os.path.join(imgs_dir, f'{idx}.png')
        if not os.path.isfile(img_path) and save_images:
            img_data, _, _ = nymeria_dp.recording_head.get_rgb_image(curr_ns)
            img = Image.fromarray(img_data.to_numpy_array())
            img = img.rotate(270, expand=True)
            img = img.resize((280, 280), Image.Resampling.LANCZOS)
            img.save(img_path)
    
    all_parts = torch.stack(all_parts) # T, nParts, 2, 7
    all_xsens = torch.stack(all_xsens)
    
    xsens_xyz, xsens_eulerxyz = process_xsens(all_xsens)
    
    ### Extract the image projection matrix of all body parts T x T x NumParts x 2
    # if the image is visible, it is where it would be seen in the image projection
    image_projection_matrix = torch.ones(all_parts.shape[0], all_parts.shape[0], all_parts.shape[1], 2, dtype=torch.int32) * -1
    for source_t, curr_ns in tqdm(enumerate(range(start_ns, end_ns, skip_ns)), total=iterations):
        rgb_calib = nymeria_dp.recording_head.vrs_dp.get_device_calibration().get_camera_calib("camera-rgb")
        T_C_Hd = rgb_calib.get_transform_device_camera().inverse() # Constant w.r.t time
        pose, _ = nymeria_dp.recording_head.get_pose(curr_ns, time_domain=TimeDomain.TIME_CODE) # Not constant w.r.t time
        T_Hd_Wd = pose.transform_world_device.inverse()
        T_C_Wd = T_C_Hd @ T_Hd_Wd
        
        tartet_t_start = max(0, source_t-4*visibility_thresh_sec)
        tartet_t_end = min(all_parts.shape[0], source_t+4*visibility_thresh_sec)
        
        for target_t in range(tartet_t_start, tartet_t_end):
            for p in range(all_parts.shape[1]):
                point = all_parts[target_t, p, 0, 4:, None] # (3, 1)
                projected_point = rgb_calib.project(T_C_Wd @ point)
                if projected_point is not None:
                    image_projection_matrix[source_t, target_t, p, :] = torch.from_numpy(projected_point).to(torch.int32)
                    
    ### Extract the body / bone lengths for each scene
    identity_tXYZ = nymeria_dp.body_dp.xsens_data[XSensConstants.k_tpose_part_tXYZ]
    identity_tXYZ = identity_tXYZ.reshape(XSensConstants.num_parts, 3)
    offsets = torch.from_numpy(identity_tXYZ - identity_tXYZ[XSensConstants.kintree_parents])
    offsets[0] = torch.zeros_like(offsets[0])

    episode_info = {
        'all_parts': all_parts,
        'xsens_xyz': xsens_xyz,
        'xsens_eulerxyz': xsens_eulerxyz,
        'image_projection_matrix': image_projection_matrix,
        'xsens_offsets': offsets,
    }        

    print("Saving episode")
    torch.save(episode_info, episode_info_pt)
    return 1

def download_episode(json_path, input_dir, ep):
    """Download a single episode - must be a top-level function for multiprocessing"""
    dl = DownloadManager(Path(json_path), out_rootdir=Path(input_dir))
    dl.download(match_key=ep, selected_groups=get_groups(), ignore_existing=True)
    return ep

def extract_episode(ep, args):
    """Extract a single episode - must be a top-level function for multiprocessing"""
    ep_input_dir = os.path.join(args.input_dir, ep)
    ep_output_dir = os.path.join(args.output_dir, ep)
    res = extract_data(ep_input_dir, ep_output_dir, fps=args.fps, visibility_thresh_sec=args.visibility_thresh_sec, save_images=args.save_images)
    if res and args.delete:
        shutil.rmtree(ep_input_dir)
    return ep, res
    
def main(args):
    if args.json_path is None:
        eps = [ep for ep in os.listdir(args.input_dir) if os.path.isdir(os.path.join(args.input_dir, ep))]
    else:
        with open(args.json_path, 'r') as f:
            json_data = json.load(f)
        eps = list(json_data['sequences'].keys())
    
    print(f"Processing {len(eps)} episodes...")
    # Run both executors concurrently - extraction starts as soon as downloads complete
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as download_executor, \
         concurrent.futures.ProcessPoolExecutor(max_workers=16) as extract_executor:
        
        # Submit all download tasks
        # download_futures = {
        #     download_executor.submit(download_episode, args.json_path, args.input_dir, ep): ep 
        #     for ep in eps
        # }
        download_futures = {}
        extract_futures = {}
        for ep in eps:
            if os.path.isdir(os.path.join(args.output_dir, ep)):
                print(f"Skipping {ep} as it is already processed")
            elif os.path.isdir(os.path.join(args.input_dir, ep)): # submit extraction task
                extract_futures[extract_executor.submit(extract_episode, ep, args)] = ep
            else: # submit download task
                download_futures[download_executor.submit(download_episode, args.json_path, args.input_dir, ep)] = ep
                
        pending_downloads = set(download_futures.keys())
        
        # Process downloads as they complete and immediately start extraction
        while pending_downloads or extract_futures:
            # Wait for either a download or extraction to complete
            all_futures = list(pending_downloads) + list(extract_futures.keys())
            if not all_futures:
                break
                
            done, not_done = concurrent.futures.wait(
                all_futures,
                return_when=concurrent.futures.FIRST_COMPLETED
            )
            
            # Process completed downloads - start extraction immediately
            for future in done:
                if future in download_futures:
                    pending_downloads.discard(future)
                    try:
                        ep = future.result()
                        print(f"Downloaded: {ep}, starting extraction...")
                        # Immediately submit extraction task
                        extract_future = extract_executor.submit(extract_episode, ep, args)
                        extract_futures[extract_future] = ep
                    except Exception as e:
                        ep = download_futures[future]
                        print(f"Error downloading {ep}: {e}")
                elif future in extract_futures:
                    # Process completed extractions
                    try:
                        ep, res = future.result()
                        print(f"Extracted: {ep}, result: {res}")
                        del extract_futures[future]
                    except Exception as e:
                        ep = extract_futures[future]
                        print(f"Error extracting {ep}: {e}")
                        del extract_futures[future]
        
        # Ensure all remaining extraction futures complete before executors shut down
        if extract_futures:
            print(f"Waiting for {len(extract_futures)} remaining extractions to complete...")
            for future in concurrent.futures.as_completed(extract_futures.keys()):
                try:
                    ep, res = future.result()
                    print(f"Extracted: {ep}, result: {res}")
                except Exception as e:
                    ep = extract_futures[future]
                    print(f"Error extracting {ep}: {e}")

    # for ep in eps:
    #     dl.download(match_key=ep, selected_groups=get_groups(), ignore_existing=True)
    #     ep_input_dir = os.path.join(args.input_dir, ep)
    #     ep_output_dir = os.path.join(args.output_dir, ep)
    #     res = extract_data(ep_input_dir, ep_output_dir, fps=args.fps, visibility_thresh_sec=args.visibility_thresh_sec, save_images=args.save_images)
    #     if res and args.delete:
    #         shutil.rmtree(ep_input_dir)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    
    parser.add_argument('--json_path', type=str, default=None, help='json path')
    parser.add_argument('--input_dir', type=str, default=None, help='input directory')
    parser.add_argument("--output_dir", type=str, default=None, help="output directory")
    
    parser.add_argument("--visibility_thresh_sec", type=int, default=4, help="visibility threshold in seconds")
    parser.add_argument("--fps", type=int, default=4, help="fps to extract videos at")
    parser.add_argument("--delete", action="store_true", help="delete input directory after processing")
    parser.add_argument("--save_images", action="store_true", help="save images to output directory")
    args = parser.parse_args()
    
    main(args)
