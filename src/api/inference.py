import cv2
import numpy as np
import onnxruntime as ort

class ONNXRoadExtractor:
    def __init__(self, model_path: str):
        # Initialize ONNX Runtime session
        self.session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
        self.input_name = self.session.get_inputs()[0].name
        
    def _preprocess(self, patch: np.ndarray) -> np.ndarray:
        # Standardize pixel values to match PyTorch training configuration
        patch = patch.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        patch = (patch - mean) / std
        
        # Convert HWC (Height, Width, Channels) to CHW format expected by ONNX
        patch = np.transpose(patch, (2, 0, 1))
        # Add batch dimension
        patch = np.expand_dims(patch, axis=0)
        return patch

    def _sigmoid(self, x: np.ndarray) -> np.ndarray:
        # ONNX outputs raw logits; manually apply sigmoid
        return 1 / (1 + np.exp(-x))

    def process_image(self, image: np.ndarray) -> np.ndarray:
        h, w, _ = image.shape
        patch_size = 256
        full_prob_map = np.zeros((h, w), dtype=np.float32)
        
        # --- SLIDING WINDOW TILING ---
        for y in range(0, h, patch_size):
            for x in range(0, w, patch_size):
                patch = image[y:y+patch_size, x:x+patch_size, :]
                
                valid_h, valid_w, _ = patch.shape
                if valid_h != patch_size or valid_w != patch_size:
                    padded_patch = np.zeros((patch_size, patch_size, 3), dtype=np.uint8)
                    padded_patch[:valid_h, :valid_w, :] = patch
                    patch = padded_patch
                    
                input_tensor = self._preprocess(patch)
                
                # Execute ONNX Computational Graph
                raw_pred = self.session.run(None, {self.input_name: input_tensor})[0]
                prob_map = self._sigmoid(raw_pred).squeeze()
                
                full_prob_map[y:y+valid_h, x:x+valid_w] = prob_map[:valid_h, :valid_w]
                
        # --- CONNECTED COMPONENTS POST-PROCESSING ---
        base_mask = (full_prob_map > 0.40).astype(np.uint8)
        
        kernel_bridge = np.ones((3, 3), np.uint8)
        closed_mask = cv2.morphologyEx(base_mask, cv2.MORPH_CLOSE, kernel_bridge, iterations=1)
        
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(closed_mask, connectivity=8)
        
        cleaned_mask = np.zeros_like(closed_mask)
        MIN_AREA = 75
        
        for i in range(1, num_labels):
            if stats[i, cv2.CC_STAT_AREA] >= MIN_AREA:
                cleaned_mask[labels == i] = 1
                
        return cleaned_mask