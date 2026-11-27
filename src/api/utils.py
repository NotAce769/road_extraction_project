import io
import cv2
import numpy as np
import rasterio
import rasterio.features
from rasterio.warp import transform_geom, transform_bounds


def mask_to_geojson(mask: np.ndarray, bbox: list) -> dict:
    """Converts a binary pixel mask and bounding box [min_lon, min_lat, max_lon, max_lat]
    into a GeoJSON FeatureCollection.
    """
    min_lon, min_lat, max_lon, max_lat = bbox
    height, width = mask.shape[:2]

    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    features = []

    for contour in contours:
        if cv2.contourArea(contour) < 10:
            continue

        coords = []
        for point in contour:
            px, py = point[0]
            lon = min_lon + (px / width) * (max_lon - min_lon)
            lat = max_lat - (py / height) * (max_lat - min_lat)
            coords.append([lon, lat])

        if len(coords) >= 3:
            coords.append(coords[0])  # Close linear ring
            features.append(
                {
                    "type": "Feature",
                    "properties": {"class": "road"},
                    "geometry": {"type": "Polygon", "coordinates": [coords]},
                }
            )

    return {
        "type": "FeatureCollection",
        "bbox": bbox,
        "features": features,
    }


def process_geotiff_to_geojson(file_bytes: bytes, model_inference_fn) -> dict:
    """Reads a GeoTIFF directly from bytes, runs model inference,
    and transforms predicted pixel contours into WGS84 (EPSG:4326) GeoJSON.
    """
    with rasterio.open(io.BytesIO(file_bytes)) as src:
        bands = [src.read(i) for i in (1, 2, 3)]
        rgb_image = np.dstack(bands)

        if rgb_image.dtype != np.uint8:
            rgb_image = cv2.normalize(
                rgb_image, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U
            )

        transform = src.transform
        crs = src.crs

        # 1. Run model inference
        mask = model_inference_fn(rgb_image)

        # 2. DEBUG: Print exact mask values to your VS Code terminal
        print(f"\n[DEBUG] Mask Shape: {mask.shape}")
        print(f"[DEBUG] Mask Min: {mask.min()}, Max: {mask.max()}")
        unique_vals = np.unique(mask)
        print(f"[DEBUG] Unique Pixel Values in Mask: {unique_vals}\n")

        # 3. Bulletproof thresholding: handles both 0/1 and 0/255 arrays
        active_mask = (mask > 127) if mask.max() > 1 else (mask > 0)

        # 4. Vectorize the binary mask
        shapes_gen = rasterio.features.shapes(
            mask.astype(np.int16), 
            mask=active_mask, 
            transform=transform
        )

        features = []
        for geom, _ in shapes_gen:
            if crs and crs.to_string() != "EPSG:4326":
                geom = transform_geom(crs, "EPSG:4326", geom)

            features.append(
                {
                    "type": "Feature",
                    "properties": {"class": "road", "confidence": 1.0},
                    "geometry": geom,
                }
            )

        bounds = src.bounds
        if crs and crs.to_string() != "EPSG:4326":
            bounds = transform_bounds(crs, "EPSG:4326", *bounds)

        return {
            "type": "FeatureCollection",
            "bbox": [bounds[0], bounds[1], bounds[2], bounds[3]],
            "features": features,
        }