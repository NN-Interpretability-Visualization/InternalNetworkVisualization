import os
import json
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

app = FastAPI(title="Torch Graph Visualizer")

# 1. Mount the static directory for CSS and JS
app.mount("/static", StaticFiles(directory="static"), name="static")

# 2. Set up templates directory
templates = Jinja2Templates(directory="templates")
MODEL_DIR = "model-jsons"

os.makedirs(MODEL_DIR, exist_ok=True)

@app.get("/", response_class=HTMLResponse)
async def serve_ui(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.get("/api/files")
async def list_files():
    try:
        files = [f for f in os.listdir(MODEL_DIR) if f.endswith('.json')]
        return {"files": sorted(files)}
    except Exception as e:
        return {"files": []}

@app.get("/api/graph/{filename}")
async def get_graph(filename: str):
    filepath = os.path.join(MODEL_DIR, filename)
    if not os.path.exists(filepath):
        raise HTTPException(status_code=404, detail="File not found")
    
    with open(filepath, 'r') as f:
        data = json.load(f)
    return data

if __name__ == "__main__":
    import uvicorn
    print("🚀 Starting Web Server on http://localhost:8000")
    uvicorn.run(app, host="0.0.0.0", port=8000)