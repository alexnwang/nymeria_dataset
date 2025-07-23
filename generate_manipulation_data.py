import argparse
import pandas as pd
import decord
import os

decord.bridge.set_bridge('native')

def main(args):
    annotation_file = args.annotation_file
    output_dir = args.output_dir
    fps = args.fps
    
    annotation_data = pd.read_csv(annotation_file)
    
    track_count = {}
    for index, row in annotation_data.iterrows():
        source_video_path = row['source_video_path']
        start_time = row['start_time']
        end_time = row['end_time']
        
        track_name = source_video_path.split('/')[-2]
        if track_name not in track_count:
            track_count[track_name] = 0
        else:
            track_count[track_name] += 1
        ex_output_dir = os.path.join(output_dir, track_name, str(track_count[track_name]))
        
        # expand start and end time by 5 seconds for a total of (15 * 4 = 60 frames)
        start_time = max(0, start_time - 5)
        end_time = end_time + 5
        
        os.makedirs(ex_output_dir, exist_ok=True)
        # Calculate the timestamps for each frame
        num_frames = int(round((end_time - start_time) * fps))
        timestamps = [start_time + i / fps for i in range(num_frames)]
        for ts in timestamps:
            output_img = os.path.join(ex_output_dir, f"{ts:.2f}.jpg")
            ffmpeg_cmd = (
            f"ffmpeg -hide_banner -loglevel error -ss {ts} -i \"{source_video_path}\" "
            f"-frames:v 1 \"{output_img}\""
            )
            os.system(ffmpeg_cmd)


    

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate manipulation data for training.")
    parser.add_argument("--annotation_file", default='/home/alexnwang/nymeria_dataset/manipulation_annotations/0708-cherry_picked_annotations.csv', type=str, help="Path to the annotation file.")
    parser.add_argument("--output_dir", default='/home/alexnwang/nymeria_dataset/manipulation_data/cherry_picked', type=str, help="Path to save the generated data.")
    parser.add_argument("--fps", type=int, default=4, help="Frames per second for the video.")
    
    args = parser.parse_args()
    main(args)