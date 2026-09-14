# GeoAI Road Extractor: CNN-Transformer Hybrid Pipeline

An end-to-end Machine Learning and Geographic Information Systems (GIS) pipeline that extracts continuous vector road networks from high-resolution optical satellite imagery. 

This repository houses a custom Hybrid CNN-Transformer model that replaces standard Convolutional bottlenecks with a Vision Transformer to achieve global structural awareness, overcoming the topological fragmentation commonly seen in traditional U-Net architectures.

## Architecture & Pipeline

1. **Input:** Optical satellite imagery (RGB).
2. **Inference:** A Hybrid U-Net model with a Multi-Head Self-Attention bottleneck predicts dense road probability maps.
3. **Post-Processing:** Morphological operations (binarization, denoising, and topological skeletonization) reduce the raster predictions to 1-pixel-wide centerlines.
4. **Vectorization:** The raster skeleton is mapped to real-world geospatial coordinates and exported as EPSG:4326 GeoJSON LineStrings.
5. **Visualization:** A FastAPI backend serves the vectors to a Leaflet.js frontend for interactive mapping.

## Key Features

* **Global Spatial Awareness:** Utilizes a PyTorch `TransformerEncoder` bottleneck to calculate relationships across all image patches simultaneously, successfully bridging occluded or low-contrast rural dirt paths.
* **Geospatial Export:** Automatically converts local pixel predictions into standard GeoJSON formats for direct integration with QGIS or ArcGIS.
* **RESTful Backend:** Fully containerized-ready FastAPI application handling asynchronous file uploads and model inference.
* **Interactive Dashboard:** Lightweight HTML/JS frontend utilizing Leaflet.js to overlay extracted road networks onto real-world street maps.

## Dataset and Metrics

Trained and evaluated on the DeepGlobe Road Extraction dataset.

| Model Architecture | Dataset Scope | Epochs | Validation IoU | Visual Topology |
| :--- | :--- | :--- | :--- | :--- |
| Baseline U-Net | 500 Images | 5 | 0.2777 | Fragmented, local bias |
| Hybrid U-Net (CPU) | 500 Images | 5 | 0.2013 | Noisy, lacks data |
| **Hybrid U-Net (GPU)** | **6,000+ Images** | **20** | **0.4888** | **Continuous, connected** |

## Technology Stack

* **Deep Learning:** PyTorch, Torchvision, Albumentations
* **Computer Vision:** OpenCV, Scikit-Image
* **Geospatial Data:** Geopandas, Rasterio, Shapely
* **Web Serving:** FastAPI, Uvicorn
* **Frontend:** HTML5, Fetch API, Leaflet.js

## Installation & Setup

1. **Clone the Repository**
   ```bash
   git clone [https://github.com/yourusername/road_extraction_project.git](https://github.com/yourusername/road_extraction_project.git)
   cd road_extraction_project

```

2. **Create a Virtual Environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows use `venv\Scripts\activate`

```


3. **Install Dependencies**
```bash
pip install -r requirements.txt

```


4. **Add Pre-Trained Weights**
Place the downloaded `best_hybrid_model.pth` file into the `./outputs/` directory.

## Running the Application

Start the local server using Uvicorn:

```bash
uvicorn src.api.main:app --reload

```

* **Interactive GIS Dashboard:** Navigate to `http://127.0.0.1:8000/` in your browser.
* **API Documentation:** Navigate to `http://127.0.0.1:8000/docs` to test the `/extract-roads/` endpoint directly via Swagger UI.

```

```