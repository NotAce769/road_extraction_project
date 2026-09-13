import os
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from src.data.dataset import DeepGlobeDataset, get_transforms
from src.models.hybrid_unet import HybridUNet
from src.training.losses import BCEDiceLoss
from src.training.metrics import calculate_iou

def train_hybrid_model():
    DATA_DIR = "./dataset/train"
    EPOCHS = 5
    BATCH_SIZE = 4
    LEARNING_RATE = 1e-4
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    
    print(f"Training Hybrid Model on device: {DEVICE}")
    os.makedirs("./outputs", exist_ok=True)

    full_dataset = DeepGlobeDataset(DATA_DIR, transform=get_transforms())
    
    subset_size = 500
    if len(full_dataset) > subset_size:
        full_dataset, _ = random_split(full_dataset, [subset_size, len(full_dataset) - subset_size])

    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # SWAP TO HYBRID ARCHITECTURE
    model = HybridUNet(in_channels=3, out_channels=1).to(DEVICE)
    criterion = BCEDiceLoss().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_val_iou = 0.0

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        
        print(f"\nHybrid Epoch {epoch+1}/{EPOCHS}")
        loop = tqdm(train_loader, leave=True)
        for images, masks in loop:
            images, masks = images.to(DEVICE), masks.to(DEVICE)
            
            predictions = model(images)
            loss = criterion(predictions, masks)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            loop.set_postfix(loss=loss.item())

        model.eval()
        val_iou = 0.0
        with torch.no_grad():
            for images, masks in val_loader:
                images, masks = images.to(DEVICE), masks.to(DEVICE)
                predictions = model(images)
                val_iou += calculate_iou(predictions, masks).item()
                
        val_iou /= len(val_loader)
        avg_train_loss = train_loss / len(train_loader)
        
        print(f"Hybrid Train Loss: {avg_train_loss:.4f} | Val IoU: {val_iou:.4f}")

        if val_iou > best_val_iou:
            best_val_iou = val_iou
            torch.save(model.state_dict(), "./outputs/best_hybrid_model.pth")
            print("--> Hybrid Model improved and saved!")

if __name__ == "__main__":
    train_hybrid_model()