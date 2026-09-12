import os
import cv2
import torch
import numpy as np
import geopandas as gpd
from shapely.geometry import LineString
from skimage.measure import label, regionprops
import albumentations as A
from albumentations.pytorch import ToTensorV2

from src.models.unet import UNet
from src.postprocessing.vectorize import clean_and_skeletonize

def pixels_to_linestrings(skeleton, bounding_box):
    """
    Converts a 1-pixel skeleton array into geospatial LineStrings.
    bounding_box = (min_lon, min_lat, max_lon, max_lat)
    """
    height, width = skeleton.shape
    min_lon, min_lat, max_lon, max_lat = bounding_box
    
    # Calculate how much longitude/latitude each pixel represents
    lon_per_pixel = (max_lon - min_lon) / width
    lat_per_pixel = (max_lat - min_lat) / height
    
    lines = []
    
    # Label each disconnected road segment uniquely
    labeled_skeleton = label(skeleton, connectivity=2)
    regions = regionprops(labeled_skeleton)
    
    for region in regions:
        # A road segment needs at least 2 pixels to form a line
        if len(region.coords) < 2:
            continue
            
        # Extract pixel coordinates (y, x)
        coords = region.coords
        
        # Sort coordinates simply by x-axis to draw a continuous line 
        # (Note: For complex, winding intersections, a graph-based TSP solver is used, 
        # but this simple sorting works well for standard MVP road segments).
        coords = coords[coords[:, 1].argsort()]
        
        geo_coords = []
        for y, x in coords:
            # Convert pixel (x, y) to geographic (Longitude, Latitude)
            # Note: y=0 is the top of the image, so we subtract from max_lat
            lon = min_lon + (x * lon_per_pixel)
            lat = max_lat - (y * lat_per_pixel)
            geo_coords.append((lon, lat))
            
        lines.append(LineString(geo_coords))
        
    return lines

def generate_geojson(image_path, model_path, output_geojson_path, device="cpu"):
    # 1. Setup model and transforms
    model = UNet(in_channels=3, out_channels=1).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()

    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    transform = A.Compose([
        A.Resize(height=256, width=256),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])
    
    input_tensor = transform(image=image)["image"].unsqueeze(0).to(device)

    # 2. Predict and Skeletonize
    with torch.no_grad():
        pred_logits = model(input_tensor)
        prob_map = torch.sigmoid(pred_logits).squeeze().cpu().numpy()

    _, skeleton = clean_and_skeletonize(prob_map, threshold=0.5, min_size=100)

    # 3. Vectorization (Mocking Mumbai Coordinates for demonstration)
    # Bounding Box approx: Bandra Kurla Complex (BKC), Mumbai
    MUMBAI_BBOX = (72.855, 19.055, 72.875, 19.075) 
    
    linestrings = pixels_to_linestrings(skeleton, MUMBAI_BBOX)
    
    if not linestrings:
        print("No roads detected to vectorize.")
        return

    # 4. Create a GeoDataFrame and Export
    gdf = gpd.GeoDataFrame(geometry=linestrings, crs="EPSG:4326")
    
    # Add some mock attribute data to the vector file
    gdf['road_class'] = 'unknown'
    gdf['ai_confidence'] = 'high'
    
    gdf.to_file(output_geojson_path, driver="GeoJSON")
    print(f"\nSuccess! Geospatial vector data saved to: {output_geojson_path}")
    print(f"Total road segments extracted: {len(gdf)}")

if __name__ == "__main__":
    DATA_DIR = "./dataset/train"
    image_files = [f for f in os.listdir(DATA_DIR) if f.endswith('_sat.jpg')]
    
    if image_files:
        test_img_path = os.path.join(DATA_DIR, image_files[10])
        MODEL_WEIGHTS = "./outputs/best_model.pth"
        OUTPUT_GEOJSON = "./outputs/extracted_roads.geojson"
        
        generate_geojson(test_img_path, MODEL_WEIGHTS, OUTPUT_GEOJSON)