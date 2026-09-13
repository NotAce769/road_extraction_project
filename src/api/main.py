import os
import uvicorn
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse

from src.postprocessing.export_vector import generate_geojson

app = FastAPI(title="AI Road Extraction API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve the frontend HTML page at the root URL
@app.get("/", response_class=HTMLResponse)
async def read_index():
    with open("src/frontend/index.html", "r") as f:
        return f.read()

@app.post("/extract-roads/")
async def extract_roads(file: UploadFile = File(...)):
    os.makedirs("./outputs/temp", exist_ok=True)
    
    temp_image_path = f"./outputs/temp/{file.filename}"
    with open(temp_image_path, "wb") as buffer:
        buffer.write(await file.read())
        
    model_path = "./outputs/best_model.pth"
    output_geojson_path = f"./outputs/temp/{file.filename.split('.')[0]}_roads.geojson"
    
    try:
        generate_geojson(
            image_path=temp_image_path, 
            model_path=model_path, 
            output_geojson_path=output_geojson_path,
            device="cpu"
        )
    except Exception as e:
        return {"error": f"Failed to process image: {str(e)}"}
        
    if os.path.exists(output_geojson_path):
        return FileResponse(
            path=output_geojson_path, 
            filename="extracted_roads.geojson",
            media_type="application/geo+json"
        )
    else:
        return {"error": "GeoJSON generation failed. No roads detected."}

if __name__ == "__main__":
    uvicorn.run("src.api.main:app", host="127.0.0.1", port=8000, reload=True)