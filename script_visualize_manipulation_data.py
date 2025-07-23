import argparse
import os
from PIL import Image
import math
import matplotlib.pyplot as plt

def main(args):
    data_dir = args.data_dir
    
    for track in [x for x in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, x))]:
        for example in os.listdir(os.path.join(data_dir, track)):
            example_dir = os.path.join(data_dir, track, example)
            output_image_path = os.path.join(data_dir, track, f"{example}.jpg")

            images = sorted([f for f in os.listdir(example_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
            num_images = len(images)

            # Context images
            context_imgs = images[:15]
            # Visible images
            visible_imgs = images[15:-1]
            # Goal image
            goal_img = images[-1]

            # Calculate grid size
            num_visible = len(visible_imgs)
            visible_rows = math.ceil(num_visible / 5)
            total_rows = 3 + visible_rows + 1  # 3 for context, visible_rows, 1 for goal

            fig, axes = plt.subplots(total_rows, 5, figsize=(15, 3 * total_rows))

            # Plot context images (first 15, 3x5 grid)
            for idx, img_name in enumerate(context_imgs):
                row, col = divmod(idx, 5)
                img = Image.open(os.path.join(example_dir, img_name))
                axes[row, col].imshow(img)
                axes[row, col].axis('off')
                axes[row, col].set_title(f'Context {idx+1}')

            # Plot visible images (next N-16, fill rows of 5)
            for idx, img_name in enumerate(visible_imgs):
                row = 3 + idx // 5
                col = idx % 5
                img = Image.open(os.path.join(example_dir, img_name))
                axes[row, col].imshow(img)
                axes[row, col].axis('off')
                axes[row, col].set_title(f'Visible {idx+1}')

            # Plot goal image (last image, on new row)
            goal_row = total_rows - 1
            img = Image.open(os.path.join(example_dir, goal_img))
            axes[goal_row, 2].imshow(img)
            axes[goal_row, 2].axis('off')
            axes[goal_row, 2].set_title('Goal')

            # Hide unused axes
            for r in range(total_rows):
                for c in range(5):
                    if not axes[r, c].has_data():
                        axes[r, c].axis('off')

            plt.tight_layout()
            plt.savefig(output_image_path)
            plt.close(fig)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize manipulation data.")
    parser.add_argument("--data_dir", type=str, default='/home/alexnwang/nymeria_dataset/manipulation_data/cherry_picked', help="Path to the directory containing manipulation data files.")

    args = parser.parse_args()
    
    main(args)