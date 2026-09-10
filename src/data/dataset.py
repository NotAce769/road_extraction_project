import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
import matplotlib.pyplot as plt

class DeepGlobeDataset(Dataset):
    def __init__(self, data_dir, transform=None):
        self.data_dir = data_dir
        self.transform = transform
        # Locate all satellite RGB image files
        self.image_names = [f for f in os.listdir(data_dir) if f.endswith('_sat.jpg')]

    def __len__(self):
        return len(self.image_names)

    def __getitem__(self, idx):
        img_name = self.image_names[idx]
        mask_name = img_name.replace('_sat.jpg', '_mask.png')
        
        img_path = os.path.join(self.data_dir, img_name)
        mask_path = os.path.join(self.data_dir, mask_name)
        
        # Load satellite image (convert BGR -> RGB)
        image = cv2.imread(img_path)
        if image is None:
            raise FileNotFoundError(f"Failed to read image at: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Load ground-truth road mask (Grayscale)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Failed to read mask at: {mask_path}")
        
        # Threshold: Roads become 1.0, background becomes 0.0
        _, mask = cv2.threshold(mask, 127, 1.0, cv2.THRESH_BINARY)
        mask = mask.astype(np.float32)

        # Apply synchronized spatial augmentations
        if self.transform:
            augmentations = self.transform(image=image, mask=mask)
            image = augmentations["image"]
            mask = augmentations["mask"]
            
        # Add channel dimension: shape becomes (1, H, W)
        mask = torch.unsqueeze(mask, 0)
        
        return image, mask

def get_transforms():
    """Spatial augmentations and standard ImageNet normalization."""
    return A.Compose([
        A.Resize(height=256, width=256),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.Normalize(
            mean=(0.485, 0.456, 0.406), 
            std=(0.229, 0.224, 0.225)
        ),
        ToTensorV2(),
    ])

def visualize_batch(dataloader):
    """Visualizes a batch of satellite tiles alongside ground-truth masks."""
    images, masks = next(iter(dataloader))
    fig, axs = plt.subplots(2, 4, figsize=(16, 8))
    
    for i in range(4):
        # Denormalize ImageNet tensors to RGB range [0, 1] for display
        img = images[i].permute(1, 2, 0).cpu().numpy()
        img = (img * [0.229, 0.224, 0.225] + [0.485, 0.456, 0.406])
        img = np.clip(img, 0, 1)
        
        mask = masks[i].permute(1, 2, 0).cpu().numpy().squeeze()
        
        axs[0, i].imshow(img)
        axs[0, i].set_title(f"Satellite Patch #{i+1}")
        axs[0, i].axis("off")
        
        axs[1, i].imshow(mask, cmap="gray")
        axs[1, i].set_title(f"Ground-Truth Mask #{i+1}")
        axs[1, i].axis("off")
        
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    DATA_DIR = "./dataset/train"
    
    if os.path.exists(DATA_DIR):
        print(f"Loading data from {DATA_DIR}...")
        dataset = DeepGlobeDataset(DATA_DIR, transform=get_transforms())
        print(f"Total training image pairs found: {len(dataset)}")
        loader = DataLoader(dataset, batch_size=4, shuffle=True)
        visualize_batch(loader)
    else:
        print(f"Error: Directory {DATA_DIR} does not exist. Verify dataset extraction path.")