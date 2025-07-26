import shutil
from nymeria.data_provider import NymeriaDataProvider
from pathlib import Path
from PIL import Image
import os
import torch
from tqdm import tqdm
import argparse
import shutil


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


def extract_data(input_dir, output_dir, fps=4):
    input_dir = Path(input_dir)
    try:
        nymeria_dp = NymeriaDataProvider(sequence_rootdir=input_dir, load_wrist=False, load_observer=False)
    except RuntimeError as e:
        print(f"Error initializing NymeriaDataProvider: {e}")
        return 0
    
    skip_ns = int(1e9 / fps)
    start_ns, end_ns = nymeria_dp._NymeriaDataProvider__get_timespan_ns()
    
    imgs_dir = os.path.join(output_dir, 'images')
    os.makedirs(imgs_dir, exist_ok=True)
    
    imgs = os.listdir(imgs_dir)
    imgs = [img for img in imgs if '.png' in img]
    
    episode_info_pt = os.path.join(output_dir, 'ep_info.pt')
    
    all_parts = []
    all_xsens = []
    
    iterations = max(0, (end_ns - start_ns) // skip_ns) + 1

    if len(imgs) == iterations:
        if os.path.isfile(episode_info_pt):
            episode_info = torch.load(episode_info_pt)
            
            required_keys = ['all_parts', 'xsens_xyz', 'xsens_eulerxyz']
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
    }
    print("Saving episode")
    torch.save(episode_info, episode_info_pt)
    return 1
    
    
def main(args):
    ep = args.ep
    ep_input_dir = os.path.join(args.input_dir, ep)
    ep_output_dir = os.path.join(args.output_dir, ep)
    
    res = extract_data(ep_input_dir, ep_output_dir, fps=args.fps)
    if res:
        shutil.rmtree(ep_input_dir)

    
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    
    parser.add_argument('--input_dir', type=str, default=None, help='input directory')
    parser.add_argument("--output_dir", type=str, default=None, help="output directory")
    
    parser.add_argument("--n", type=int, default=2, help="number of episodes to process, -1 for all")
    parser.add_argument("--fps", type=int, default=4, help="fps to extract videos at")
    parser.add_argument("--ep", type=str)
    args = parser.parse_args()
    
    main(args)
