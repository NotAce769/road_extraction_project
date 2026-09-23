import cv2
import numpy as np

def mask_to_geojson(mask: np.ndarray, bbox: list) -> dict:
    # bbox format: [min_lon, min_lat, max_lon, max_lat]
    min_lon, min_lat, max_lon, max_lat = bbox
    height, width = mask.shape
    
    # Ensure mask is 8-bit single channel for OpenCV contour detection
    mask_uint8 = (mask * 255).astype(np.uint8)
    
    # Extract external contours
    contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    features = []
    for contour in contours:
        # Simplify contours to reduce GeoJSON file size (Douglas-Peucker algorithm)
        epsilon = 0.001 * cv2.arcLength(contour, True)
        approx_contour = cv2.approxPolyDP(contour, epsilon, True)
        
        # A valid GeoJSON polygon requires at least 3 coordinates (4 including the closed loop)
        if len(approx_contour) < 3:
            continue
            
        geo_coords = []
        for point in approx_contour:
            x, y = point[0]
            # Translate pixel (x, y) to geographic (lon, lat)
            lon = min_lon + (x / width) * (max_lon - min_lon)
            lat = max_lat - (y / height) * (max_lat - min_lat)
            geo_coords.append([lon, lat])
            
        # Close the linear ring
        geo_coords.append(geo_coords[0])
        
        feature = {
            "type": "Feature",
            "properties": {"class": "road"},
            "geometry": {
                "type": "Polygon",
                "coordinates": [geo_coords]
            }
        }
        features.append(feature)
        
    return {
        "type": "FeatureCollection",
        "features": features
    }