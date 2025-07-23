import argparse
import os

import pandas as pd
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from qwen_vl_utils import process_vision_info
import torch

VERBS = ["pick", "reach", "grab"]
PICKUP_TEMPLATE = """
The following clip, has the following description: {description}.
Tell me if you see the person wearing the camera ("C") pick up, reach for, or grab something with their hands. 
If they do, answer with the object they picked up, reached for or grabbed and the exact second it occurs:"{{object}}:{{second}}". If they do not, answer with just "{{None}}".
"""

NARRATE_TEMPLATE = """
You are seeing a 5-second video clip of your own perspective. Describe what you are doing in the video, particularly where you are looking and what you are doing. Use concise, action-based language.
Respond in a single sentence referring to yourself as C. For example: "C is waving their right hand at their friend while walking down the hallway."
"""
SIMILARITY_TEMPLATE = """
Given the following video clip and a narration, rate how well the narration matches the visible content of the video. Return only a single number between 0 (no match) and 1 (perfect match), reflecting how accurately the narration describes the video.

Narration: {narration}
"""



def create_message_template(text, video_path):
    return [
        {
            "role": "user",
            "content": [
                {
                    "type": "video",
                    "video": video_path,
                    "resized_height": 840,
                    "resized_width": 840,
                    "nframes": 5
                },
                {"type": "text", "text": text},
            ],
        }
    ]

def video_inference(model, processor, messages):
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, video_inputs, video_kwargs = process_vision_info(messages, return_video_kwargs=True)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
        **video_kwargs,
    )
    inputs = inputs.to("cuda")

    # Inference
    generated_ids = model.generate(**inputs, max_new_tokens=128)
    generated_ids_trimmed = [
        out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    return output_text[0]

def load_model(model_name):
    return (Qwen2_5_VLForConditionalGeneration.from_pretrained(model_name, torch_dtype="auto", device_map="auto"),
            AutoProcessor.from_pretrained(model_name))

@torch.no_grad()
def main(args):
    print("CUDA available:", torch.cuda.is_available())
    print("CUDA device count:", torch.cuda.device_count())
    for i in range(torch.cuda.device_count()):
        print(f"CUDA device {i}: {torch.cuda.get_device_name(i)}")
        
    video_clip_dir = args.video_clip_dir
    data_dir = args.data_dir
    tracks = os.listdir(data_dir)
    
    out_dir = args.output_dir
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)

    model, processor = load_model(args.model_name)
    # model = None
    # processor = AutoProcessor.from_pretrained(args.model_name, trust_remote_code=True)
    
    out_file = open(os.path.join(out_dir, "qwen_ranking_results.txt"), "w")
    
    count = {"atomic_action": 0, "motion_narration": 0}
    for track in tracks:
        for annotations in ['atomic_action', 'motion_narration']:
            annotation_file = os.path.join(data_dir, track, 'narration', f"{annotations}-aligned.csv")
            if not os.path.exists(annotation_file):
                print(f"Skipping {annotation_file} as it does not exist.")
                continue
            annotation_data = pd.read_csv(annotation_file, delimiter=',', quotechar='"')
            
            if not os.path.exists(os.path.join(video_clip_dir, track)):
                print(f"Skipping track {track} as video clip directory does not exist.")
                continue

            for _, (start_idx, end_idx, description) in annotation_data.iterrows():
                video_path = os.path.join(video_clip_dir, track, "narration_vis", annotations, f"{start_idx}_{end_idx}.mp4")
                if not os.path.exists(video_path) or not isinstance(description, str):
                    continue
                
                if not any(verb in description.lower() for verb in VERBS):
                    continue
                
                count[annotations] += 1
                annotated_dir = os.path.join("/home/alexnwang/nymeria_dataset/processed_data", track, "narration_vis", annotations)
                if os.path.exists(annotated_dir):
                    annotated_files = [f for f in os.listdir(annotated_dir) if f.startswith(f"{start_idx}_{end_idx}")]
                annotated_video = os.path.join(annotated_dir, annotated_files[0])
                
                template = create_message_template(
                    text=PICKUP_TEMPLATE.format(description=description),
                    video_path=video_path,
                )
                
                print("="*40)
                print(f"Processing video: {video_path}")
                print(f"Annotated video: {annotated_video}")
                print("-"*40)
                print(description)  # Print first 50 chars of description
                print("-"*40)
                result = video_inference(model, processor, template)
                print(result)
                out_file.write(f"{video_path}\t{result}\n")
    breakpoint()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Split narrations into video segments and evaluate with Qwen 2.5 VL 3B Instruct AWQ")
    
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct", help="Name of the Qwen model to use")
    parser.add_argument("--data_dir", type=str, default="/home/alexnwang/nymeria_download", help="Directory containing narration CSV files")
    parser.add_argument("--video_clip_dir", type=str, default="/home/alexnwang/nymeria_dataset/video_splits", help="Directory to save the split narration videos")
    parser.add_argument("--output_dir", type=str, default="/home/alexnwang/nymeria_dataset/qwen_result", help="Directory to save the output results")

    args = parser.parse_args()
    
    main(args)