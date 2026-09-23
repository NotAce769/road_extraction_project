from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
import uvicorn
import numpy as np
import cv2
from .inference import ONNXRoadExtractor

app = FastAPI(title="GeoAI Road Extractor API", version="1.0")
extractor = ONNXRoadExtractor(model_path="./outputs/hybrid_model.onnx")

@app.post("/extract-roads/")
async def extract_roads(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff')):
        raise HTTPException(status_code=400, detail="Unsupported file format.")
    
    try:
        # Read the uploaded file directly into memory asynchronously
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Run the ONNX Sliding Window Inference
        # (This function will house the Connected Components logic we built in demo.ipynb)
        prediction_mask = extractor.process_image(image)
        
        # For phase 2, we return structural metadata. In phase 3, we will convert this to GeoJSON.
        road_pixel_count = int(np.sum(prediction_mask > 0))
        
        return JSONResponse(content={
            "status": "success",
            "message": "Topological extraction complete.",
            "road_pixel_area": road_pixel_count,
            # In a production environment, you would save the mask to an S3 bucket and return the URL here.
            "status_code": 200
        })

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run("src.api.main:app", host="0.0.0.0", port=8000, reload=True)