import os
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
import albumentations as A
from albumentations.pytorch import ToTensorV2

from src.models.hybrid_unet import HybridUNet

def get_inference_transforms():
    return A.Compose([
        A.Resize(height=256, width=256),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])

def predict_and_visualize(image_path, mask_path, model_path, device="cpu"):
    # Load the HYBRID model
    model = HybridUNet(in_channels=3, out_channels=1).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()

    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    gt_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    _, gt_mask = cv2.threshold(gt_mask, 127, 255, cv2.THRESH_BINARY)
    
    transforms = get_inference_transforms()
    input_tensor = transforms(image=image)["image"].unsqueeze(0).to(device)

    with torch.no_grad():
        raw_prediction = model(input_tensor)
        probability_map = torch.sigmoid(raw_prediction)
        binary_prediction = (probability_map > 0.5).float()

    pred_mask = binary_prediction.squeeze().cpu().numpy()
    
    img_display = input_tensor.squeeze().cpu().numpy().transpose(1, 2, 0)
    img_display = (img_display * [0.229, 0.224, 0.225] + [0.485, 0.456, 0.406])
    img_display = np.clip(img_display, 0, 1)

    fig, axs = plt.subplots(1, 3, figsize=(15, 5))
    
    axs[0].imshow(img_display)
    axs[0].set_title("Input Satellite Image")
    axs[0].axis("off")
    
    axs[1].imshow(gt_mask, cmap="gray")
    axs[1].set_title("Ground Truth Mask")
    axs[1].axis("off")
    
    axs[2].imshow(pred_mask, cmap="gray")
    axs[2].set_title("Hybrid AI Predicted Mask")
    axs[2].axis("off")
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    DATA_DIR = "./dataset/train"
    image_files = [f for f in os.listdir(DATA_DIR) if f.endswith('_sat.jpg')]
    
    if image_files:
        test_img_name = image_files[10] # Using the exact same image as baseline
        test_img_path = os.path.join(DATA_DIR, test_img_name)
        test_mask_path = test_img_path.replace('_sat.jpg', '_mask.png')
        
        # Load the Hybrid weights
        MODEL_WEIGHTS = "./outputs/best_hybrid_model.pth"
        
        print(f"Running Hybrid inference on {test_img_name}...")
        predict_and_visualize(test_img_path, test_mask_path, MODEL_WEIGHTS)