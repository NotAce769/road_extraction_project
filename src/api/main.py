import json
import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn

from .inference import ONNXRoadExtractor
from .utils import mask_to_geojson, process_geotiff_to_geojson

app = FastAPI(title="GeoAI Road Extractor API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

extractor = ONNXRoadExtractor(model_path="./outputs/hybrid_model.onnx")


@app.post("/extract-roads/")
async def extract_roads(
    file: UploadFile = File(...),
    bbox: str = Form("[72.82, 18.96, 72.84, 18.98]"),
):
    """Processes standard raster images (.jpg, .png) with manual bounding box."""
    if not file.filename.lower().endswith(
        (".png", ".jpg", ".jpeg", ".tif", ".tiff")
    ):
        raise HTTPException(status_code=400, detail="Unsupported file format.")

    try:
        if bbox.startswith("[") and bbox.endswith("]"):
            bounding_box = json.loads(bbox)
        else:
            bounding_box = [float(coord.strip()) for coord in bbox.split(",")]

        if len(bounding_box) != 4:
            raise ValueError("Bounding box must contain exactly 4 coordinates.")

        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        prediction_mask = extractor.process_image(image)
        geojson_data = mask_to_geojson(prediction_mask, bounding_box)

        return JSONResponse(
            content={
                "status": "success",
                "message": "Extraction complete.",
                "data": geojson_data,
            }
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/extract-geotiff/")
async def extract_geotiff(file: UploadFile = File(...)):
    """Processes GeoTIFF files (.tif, .tiff) using embedded geospatial metadata."""
    if not file.filename.lower().endswith((".tif", ".tiff")):
        raise HTTPException(
            status_code=400, detail="Endpoint requires a GeoTIFF (.tif, .tiff)"
        )

    try:
        file_bytes = await file.read()
        geojson_data = process_geotiff_to_geojson(
            file_bytes, extractor.process_image
        )

        return JSONResponse(
            content={
                "status": "success",
                "message": "Georeferenced extraction complete.",
                "data": geojson_data,
            }
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    uvicorn.run("src.api.main:app", host="0.0.0.0", port=8000, reload=True)