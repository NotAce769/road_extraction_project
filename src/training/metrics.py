import torch

def calculate_iou(preds, targets, threshold=0.5):
    """
    Calculates Intersection over Union (IoU) for binary segmentation.
    """
    # Convert raw logits to probabilities
    preds = torch.sigmoid(preds)
    
    # Binarize predictions based on confidence threshold
    preds = (preds > threshold).float()
    
    # Flatten tensors
    preds = preds.view(-1)
    targets = targets.view(-1)
    
    intersection = (preds * targets).sum()
    union = preds.sum() + targets.sum() - intersection
    
    if union == 0:
        return torch.tensor(1.0) # Avoid division by zero if both masks are empty
        
    return intersection / union