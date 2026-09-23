from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse
import uvicorn
import numpy as np
import cv2
import json

from .inference import ONNXRoadExtractor
from .utils import mask_to_geojson

from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="GeoAI Road Extractor API", version="1.0")

# Allow browsers to accept data from this API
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
    # Default bounding box simulating a small patch in Mumbai for testing
    bbox: str = Form("[72.82, 18.96, 72.84, 18.98]") 
):
    if not file.filename.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff')):
        raise HTTPException(status_code=400, detail="Unsupported file format.")
    
    try:
        # Robust parsing: Handle both strict JSON arrays and raw comma-separated strings
        if bbox.startswith("[") and bbox.endswith("]"):
            bounding_box = json.loads(bbox)
        else:
            # Convert raw "72.82, 18.96, 72.84, 18.98" into a list of floats
            bounding_box = [float(coord.strip()) for coord in bbox.split(",")]
            
        if len(bounding_box) != 4:
            raise ValueError("Bounding box must contain exactly 4 coordinates.")
            
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        prediction_mask = extractor.process_image(image)
        
        # Generate the GeoJSON payload
        geojson_data = mask_to_geojson(prediction_mask, bounding_box)
        
        return JSONResponse(content={
            "status": "success",
            "message": "Topological extraction and vectorization complete.",
            "data": geojson_data
        })

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run("src.api.main:app", host="0.0.0.0", port=8000, reload=True)