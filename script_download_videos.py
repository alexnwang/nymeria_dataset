import argparse
import json
import requests

def main(args):
    with open(args.json, 'r') as file:
        data = json.load(file)
        
    for sequence_name, sequence_data in data['sequences'].items():
        video_download_data = sequence_data['video_main_rgb']
        output_fp = f"{args.output_dir}/{sequence_name}/{video_download_data['filename']}"
        
        response = requests.get(video_download_data['download_url'], stream=True)
        with open(output_fp, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download videos from a JSON file.")
    parser.add_argument('--json', type=str, default="/home/alexnwang/nymeria_dataset/nymeria_download_urls-narration_filtered.json", help='Path to the JSON file containing video URLs.')
    parser.add_argument('--output_dir', type=str, default="/home/alexnwang/nymeria_download", help='Directory to save downloaded videos.')
    args = parser.parse_args()
    
    main(args)