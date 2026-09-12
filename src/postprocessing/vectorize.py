import os
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
from skimage.morphology import skeletonize, remove_small_objects
from albumentations.pytorch import ToTensorV2
import albumentations as A

from src.models.unet import UNet

def clean_and_skeletonize(probability_map, threshold=0.5, min_size=50):
    """
    Converts a raw probability map into a cleaned 1-pixel wide centerline.
    """
    # 1. Thresholding
    binary_mask = (probability_map > threshold).astype(bool)
    
    # 2. Noise Removal (remove small isolated blobs)
    cleaned_mask = remove_small_objects(binary_mask, min_size=min_size)
    
    # 3. Skeletonization (thin to 1 pixel)
    skeleton = skeletonize(cleaned_mask)
    
    return cleaned_mask, skeleton

def visualize_skeleton(image_path, model_path, device="cpu"):
    # Load model
    model = UNet(in_channels=3, out_channels=1).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()

    # Load and preprocess image
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    transform = A.Compose([
        A.Resize(height=256, width=256),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])
    
    input_tensor = transform(image=image)["image"].unsqueeze(0).to(device)

    # Predict
    with torch.no_grad():
        pred_logits = model(input_tensor)
        prob_map = torch.sigmoid(pred_logits).squeeze().cpu().numpy()

    # Post-process
    cleaned_mask, skeleton = clean_and_skeletonize(prob_map, threshold=0.5, min_size=100)

    # Denormalize image for display
    img_display = input_tensor.squeeze().cpu().numpy().transpose(1, 2, 0)
    img_display = (img_display * [0.229, 0.224, 0.225] + [0.485, 0.456, 0.406])
    img_display = np.clip(img_display, 0, 1)

    # Plotting
    fig, axs = plt.subplots(1, 4, figsize=(20, 5))
    
    axs[0].imshow(img_display)
    axs[0].set_title("1. Original Image")
    axs[0].axis("off")
    
    axs[1].imshow(prob_map > 0.5, cmap="gray")
    axs[1].set_title("2. Raw AI Prediction")
    axs[1].axis("off")
    
    axs[2].imshow(cleaned_mask, cmap="gray")
    axs[2].set_title("3. Cleaned Mask (Noise Removed)")
    axs[2].axis("off")
    
    # Overlay skeleton on original image for the final view
    axs[3].imshow(img_display)
    # Highlight skeleton pixels in bright red
    y, x = np.where(skeleton)
    axs[3].scatter(x, y, color='red', s=1) 
    axs[3].set_title("4. Final Centerline Skeleton")
    axs[3].axis("off")
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    DATA_DIR = "./dataset/train"
    image_files = [f for f in os.listdir(DATA_DIR) if f.endswith('_sat.jpg')]
    
    if image_files:
        test_img_path = os.path.join(DATA_DIR, image_files[10]) # Using the same image
        MODEL_WEIGHTS = "./outputs/best_model.pth"
        
        print("Running post-processing and skeletonization...")
        visualize_skeleton(test_img_path, MODEL_WEIGHTS)