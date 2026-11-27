import cv2
import numpy as np
import onnxruntime as ort


class ONNXRoadExtractor:
    def __init__(self, model_path: str):
        """Initializes the ONNX inference session."""
        self.session = ort.InferenceSession(
            model_path, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name

    def process_image(self, image_rgb: np.ndarray) -> np.ndarray:
        """
        Preprocesses the image, runs ONNX inference, and returns a binary mask (0 or 255).
        """
        original_h, original_w = image_rgb.shape[:2]

        # 1. Resize to match the 256x256 resolution the model was trained on
        resized = cv2.resize(image_rgb, (256, 256), interpolation=cv2.INTER_LINEAR)

        # 2. Apply ImageNet normalization (matches Albumentations transforms used in training)
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        norm_img = (resized / 255.0 - mean) / std

        # 3. Transpose from (Height, Width, Channels) to (Batch, Channels, Height, Width)
        input_tensor = norm_img.transpose(2, 0, 1)[np.newaxis, ...].astype(np.float32)

        # 4. Run inference through the ONNX runtime
        ort_outs = self.session.run(None, {self.input_name: input_tensor})
        raw_pred = ort_outs[0]

        # 5. Apply sigmoid to convert raw logits to probabilities (0.0 to 1.0)
        prob_map = 1.0 / (1.0 + np.exp(-raw_pred))

        # 6. Apply lowered threshold (0.25) to catch faint rural roads, 
        #    and scale explicitly to 255 for the rasterio polygonizer.
        binary_pred = (prob_map.squeeze() > 0.25).astype(np.uint8) * 255

        # 7. Resize the mask back to the original input dimensions so the geographic affine transform aligns perfectly
        full_mask = cv2.resize(
            binary_pred, 
            (original_w, original_h), 
            interpolation=cv2.INTER_NEAREST
        )

        return full_mask