import os
import sys
import argparse
import cv2
import numpy as np
import rasterio
from rasterio.transform import from_bounds

def convert_image_to_geotiff(
    input_path: str,
    output_path: str,
    min_lon: float,
    min_lat: float,
    max_lon: float,
    max_lat: float,
    crs: str = "EPSG:4326"
):
    """
    Converts any 2D raster image (JPG, PNG, BMP, etc.) into a georeferenced GeoTIFF.
    
    Args:
        input_path: Path to the input image file.
        output_path: Destination path for the generated .tif file.
        min_lon: Minimum longitude (Western boundary).
        min_lat: Minimum latitude (Southern boundary).
        max_lon: Maximum longitude (Eastern boundary).
        max_lat: Maximum latitude (Northern boundary).
        crs: Coordinate Reference System (defaults to WGS84 - EPSG:4326).
    """
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input image not found: {input_path}")

    # Read image preserving original channels
    img = cv2.imread(input_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Failed to read image at: {input_path}")

    # Handle grayscale, RGB, and RGBA channels
    if len(img.shape) == 2:
        # Grayscale -> shape (H, W) -> expand to (1, H, W)
        height, width = img.shape
        count = 1
        img_transposed = np.expand_dims(img, axis=0)
    elif len(img.shape) == 3:
        height, width, channels = img.shape
        if channels == 4:
            # Drop alpha channel and convert BGR -> RGB
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
            count = 3
        elif channels == 3:
            # Convert OpenCV default BGR -> RGB
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            count = 3
        else:
            count = channels
        
        # Transpose from (Height, Width, Channels) to rasterio format: (Channels, Height, Width)
        img_transposed = img.transpose(2, 0, 1)
    else:
        raise ValueError(f"Unexpected image dimensions: {img.shape}")

    # Compute the affine transformation matrix matching pixel bounds to lat/lon coordinates
    transform = from_bounds(min_lon, min_lat, max_lon, max_lat, width, height)

    # Ensure output directory exists
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    # Write out the georeferenced GeoTIFF
    with rasterio.open(
        output_path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=count,
        dtype=img_transposed.dtype,
        crs=crs,
        transform=transform,
        compress="lzw"  # Lossless compression to keep file size lightweight
    ) as dst:
        dst.write(img_transposed)

    print(f"[SUCCESS] Georeferenced image created at: {output_path}")
    print(f"          Dimensions : {width}x{height} (Channels: {count})")
    print(f"          Bounds     : [{min_lon}, {min_lat}, {max_lon}, {max_lat}]")
    print(f"          CRS        : {crs}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert any image to a georeferenced GeoTIFF (.tif)")
    parser.add_argument("--input", "-i", type=str, required=True, help="Path to input image (.jpg, .png, etc.)")
    parser.add_argument("--output", "-o", type=str, default=None, help="Path to output .tif (optional)")
    parser.add_argument("--bbox", "-b", type=float, nargs=4, default=[72.82, 18.96, 72.84, 18.98],
                        metavar=("MIN_LON", "MIN_LAT", "MAX_LON", "MAX_LAT"),
                        help="Bounding box coordinates in min_lon min_lat max_lon max_lat (default: Mumbai test box)")
    parser.add_argument("--crs", type=str, default="EPSG:4326", help="Coordinate system (default: EPSG:4326)")

    args = parser.parse_args()

    # Default output path mirrors input file name with a .tif extension
    if not args.output:
        base, _ = os.path.splitext(args.input)
        args.output = f"{base}_georeferenced.tif"

    convert_image_to_geotiff(
        input_path=args.input,
        output_path=args.output,
        min_lon=args.bbox[0],
        min_lat=args.bbox[1],
        max_lon=args.bbox[2],
        max_lat=args.bbox[3],
        crs=args.crs
    )