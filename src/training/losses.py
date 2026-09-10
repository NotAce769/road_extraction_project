import torch
import torch.nn as nn

class BCEDiceLoss(nn.Module):
    def __init__(self):
        super(BCEDiceLoss, self).__init__()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, inputs, targets, smooth=1.0):
        bce_loss = self.bce(inputs, targets)
        
        inputs = torch.sigmoid(inputs)
        
        inputs = inputs.view(-1)
        targets = targets.view(-1)
        
        intersection = (inputs * targets).sum()
        dice = (2. * intersection + smooth) / (inputs.sum() + targets.sum() + smooth)
        dice_loss = 1.0 - dice
        
        return bce_loss + dice_loss

if __name__ == "__main__":
    loss_fn = BCEDiceLoss()
    fake_preds = torch.randn(4, 1, 256, 256)
    fake_targets = torch.randint(0, 2, (4, 1, 256, 256)).float()
    
    loss = loss_fn(fake_preds, fake_targets)
    print(f"Calculated BCE+Dice Loss: {loss.item():.4f}")