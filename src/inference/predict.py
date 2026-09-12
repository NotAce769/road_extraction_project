import os
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
import albumentations as A
from albumentations.pytorch import ToTensorV2

# Import our U-Net architecture
from src.models.unet import UNet

def get_inference_transforms():
    """Only resize and normalize; no random augmentations for inference."""
    return A.Compose([
        A.Resize(height=256, width=256),
        A.Normalize(
            mean=(0.485, 0.456, 0.406), 
            std=(0.229, 0.224, 0.225)
        ),
        ToTensorV2(),
    ])

def predict_and_visualize(image_path, mask_path, model_path, device="cpu"):
    # 1. Load the trained model
    model = UNet(in_channels=3, out_channels=1).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()

    # 2. Load and preprocess the image
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Load the ground truth mask for comparison
    gt_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    _, gt_mask = cv2.threshold(gt_mask, 127, 255, cv2.THRESH_BINARY)
    
    # Apply inference transforms
    transforms = get_inference_transforms()
    augmented = transforms(image=image)
    input_tensor = augmented["image"].unsqueeze(0).to(device) # Add batch dimension

    # 3. Run Inference
    with torch.no_grad():
        raw_prediction = model(input_tensor)
        # Convert logits to probabilities (0 to 1)
        probability_map = torch.sigmoid(raw_prediction)
        # Apply 50% confidence threshold
        binary_prediction = (probability_map > 0.5).float()

    # 4. Post-process tensors back to numpy arrays for visualization
    # Remove batch and channel dimensions
    pred_mask = binary_prediction.squeeze().cpu().numpy()
    
    # Denormalize the original image for plotting
    img_display = input_tensor.squeeze().cpu().numpy().transpose(1, 2, 0)
    img_display = (img_display * [0.229, 0.224, 0.225] + [0.485, 0.456, 0.406])
    img_display = np.clip(img_display, 0, 1)

    # 5. Plot the results
    fig, axs = plt.subplots(1, 3, figsize=(15, 5))
    
    axs[0].imshow(img_display)
    axs[0].set_title("Input Satellite Image")
    axs[0].axis("off")
    
    axs[1].imshow(gt_mask, cmap="gray")
    axs[1].set_title("Ground Truth Mask")
    axs[1].axis("off")
    
    axs[2].imshow(pred_mask, cmap="gray")
    axs[2].set_title("AI Predicted Mask")
    axs[2].axis("off")
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # Select a random image from the training set to test the pipeline
    # (In a real scenario, we would use an image from the test set)
    DATA_DIR = "./dataset/train"
    image_files = [f for f in os.listdir(DATA_DIR) if f.endswith('_sat.jpg')]
    
    if image_files:
        test_img_name = image_files[10] # Picking the 11th image arbitrarily
        test_img_path = os.path.join(DATA_DIR, test_img_name)
        test_mask_path = test_img_path.replace('_sat.jpg', '_mask.png')
        
        MODEL_WEIGHTS = "./outputs/best_model.pth"
        
        print(f"Running inference on {test_img_name}...")
        predict_and_visualize(test_img_path, test_mask_path, MODEL_WEIGHTS)
    else:
        print("No images found in dataset directory.")