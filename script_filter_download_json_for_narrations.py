from collections import defaultdict
import json
import random

JSON_PATH = "/home/alexnwang/nymeria_dataset/nymeria_download_urls.json"

OUT_PATH = f"{JSON_PATH.split('/')[-1].split('.')[0]}-narration_filtered.json"

with open(JSON_PATH, 'r') as file:
    data = json.load(file)

del_keys = []
for sequence_name in data['sequences']:
    sequence_keys = data['sequences'][sequence_name].keys()
    if "narration_atomic_action_csv" in sequence_keys or "narration_motion_narration_csv" in sequence_keys:
        continue
    else:
        del_keys.append(sequence_name)

for key in del_keys:
    del data['sequences'][key]

random.seed(42)
keys = list(data['sequences'].keys())
random.shuffle(keys)
for key in keys[:int(len(keys) * 0.95)]:
    del data['sequences'][key]

len(data['sequences'])  # This will show the number of sequences after filtering
    
print(f"Filtered out {len(del_keys)} sequences without narration data.")

atomic_action_count = 0
motion_narration_count = 0
bytes = 0

data_size = defaultdict(int)
for seq in data['sequences'].values():
    if "narration_atomic_action_csv" in seq:
        atomic_action_count += 1
    if "narration_motion_narration_csv" in seq:
        motion_narration_count += 1
    for seq_key, seq_values in seq.items():
        data_size[seq_key] += seq_values['file_size_bytes']
        bytes += seq_values['file_size_bytes']

print(f"Sequences with 'narration_atomic_action_csv': {atomic_action_count}")
print(f"Sequences with 'narration_motion_narration_csv': {motion_narration_count}")
print(f"Total file size in bytes: {bytes}, {bytes / (1024 * 1024):.2f} MB, {bytes / (1024 * 1024 * 1024):.2f} GB")

for key, size in data_size.items():
    print(f"{key}: {size} bytes, {size / (1024 * 1024):.2f} MB, {size / (1024 * 1024 * 1024):.2f} GB")
with open(OUT_PATH, 'w') as file:
    json.dump(data, file, indent=4)