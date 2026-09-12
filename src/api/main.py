import os
import uvicorn
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware

# Import our completed ML pipeline
from src.postprocessing.export_vector import generate_geojson

app = FastAPI(title="AI Road Extraction API", version="1.0")

# Allow frontend applications to talk to this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/extract-roads/")
async def extract_roads(file: UploadFile = File(...)):
    """
    Endpoint that accepts a satellite image, runs the AI model, 
    and returns a vector GeoJSON file.
    """
    os.makedirs("./outputs/temp", exist_ok=True)
    
    # 1. Save the uploaded image temporarily
    temp_image_path = f"./outputs/temp/{file.filename}"
    with open(temp_image_path, "wb") as buffer:
        buffer.write(await file.read())
        
    # 2. Define pipeline paths
    model_path = "./outputs/best_model.pth"
    output_geojson_path = f"./outputs/temp/{file.filename.split('.')[0]}_roads.geojson"
    
    # 3. Run the ML pipeline
    try:
        generate_geojson(
            image_path=temp_image_path, 
            model_path=model_path, 
            output_geojson_path=output_geojson_path,
            device="cpu"
        )
    except Exception as e:
        return {"error": f"Failed to process image: {str(e)}"}
        
    # 4. Return the GeoJSON file directly to the user
    if os.path.exists(output_geojson_path):
        return FileResponse(
            path=output_geojson_path, 
            filename="extracted_roads.geojson",
            media_type="application/geo+json"
        )
    else:
        return {"error": "GeoJSON generation failed. No roads detected."}

if __name__ == "__main__":
    print("Starting AI Road Extraction Server...")
    # Run the server on local port 8000
    uvicorn.run("src.api.main:app", host="127.0.0.1", port=8000, reload=True)