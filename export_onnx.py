import torch
import os
from src.models.hybrid_unet import HybridUNet

# Configuration
DEVICE = "cpu"  # Export on CPU to ensure maximum compatibility
WEIGHTS_PATH = "./outputs/best_hybrid_model.pth"
ONNX_OUTPUT_PATH = "./outputs/hybrid_model.onnx"

def export_model():
    print("Loading PyTorch model...")
    model = HybridUNet(in_channels=3, out_channels=1).to(DEVICE)
    
    # Load the checkpoint dictionary
    checkpoint = torch.load(WEIGHTS_PATH, map_location=DEVICE, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # Create a dummy input tensor that matches a single patch size (Batch=1, Channels=3, H=256, W=256)
    dummy_input = torch.randn(1, 3, 256, 256, device=DEVICE)

    print(f"Exporting to {ONNX_OUTPUT_PATH}...")
    torch.onnx.export(
        model, 
        dummy_input, 
        ONNX_OUTPUT_PATH,
        export_params=True,
        opset_version=14,          # Opset 14 supports advanced Transformer operations
        do_constant_folding=True,  # Optimizes constant operations for faster inference
        input_names=['input_image'],
        output_names=['probability_map'],
        dynamic_axes={
            'input_image': {0: 'batch_size'},    # Allow variable batch sizes later
            'probability_map': {0: 'batch_size'}
        }
    )
    
    print("✅ Model successfully exported to ONNX format. PyTorch is no longer required for inference.")

if __name__ == "__main__":
    export_model()