
# Torch Graph Visualizer: Interactive Computation Graph Heatmaps

### Overview

The Torch Graph Visualizer is an end-to-end debugging and visualization tool for PyTorch models. Instead of relying on static text summaries, this tool maps the entire forward and backward pass into an interactive, bidirectional network graph.

By treating **Nodes as Activations** and **Edges as Operations (Weights & Gradients)**, and color-coding them based on their statistical variance, the tool acts as a real-time heatmap to instantly diagnose dead neurons, vanishing gradients, or exploding activations.

### Project Directory Structure

The codebase is highly modular, separating the PyTorch extraction logic, the model definitions, and the FastAPI web server.

```text
high-level-viz/
│
├── app.py                  # FastAPI Backend Server
├── main.py                 # Execution script to run models and generate JSONs
│
├── model-jsons/            # Output directory for the generated graph JSON files
│
├── models/                 # PyTorch model definitions
│   ├── simple_mlp.py       # 3-Layer Dense Network
│   ├── simple_resnet.py    # Mini ResNet with custom AddOp skip connections
│   └── simple_transf.py    # 3-Layer Transformer built from scratch
│
├── static/                 # Frontend assets
│   ├── style.css           # Light Theme styling
│   └── script.js           # Vis.js graph rendering logic
│
├── templates/              # Frontend UI
│   └── index.html          # Main HTML layout
│
└── utils/                  
    ├── __init__.py
    └── graph_gen.py        # Core PyTorch hooks and JSON extraction logic

```

### System Architecture

#### 1. The PyTorch Extractor (`utils/graph_gen.py`)

This contains the `ModelGraphVisualizer` class. It uses PyTorch's native `register_forward_hook` and `register_full_backward_hook` to intercept data flow without modifying your actual `nn.Module` code. It extracts tensor shapes, means ($\mu$), and standard deviations ($\sigma$), and structures them into a sequential computation graph.

#### 2. Model Execution (`main.py` & `models/`)

The `main.py` script imports the required models from the `models/` directory, attaches the `ModelGraphVisualizer`, passes dummy inputs through the forward and backward passes, and exports the resulting JSON into the `model-jsons/` folder.

#### 3. The Web App (`app.py`, `templates/`, `static/`)

A FastAPI backend (`app.py`) serves the static assets and provides an API endpoint to list and fetch the generated JSON files. The frontend uses `vis-network` (via JavaScript) to render the graph in a clean Light Theme, complete with an interactive physics engine and variance-based color scaling.

---

### Core Functionalities & Features

* **Statistical Tensor Summaries:** To prevent massive memory overhead, the tool does not save raw multi-dimensional tensors. Instead, it computes and exports tensor shapes, means, and standard deviations.
* **Bidirectional Flow (FP & BP):** * **Forward Pass (FP):** Drawn as a Left-to-Right arrow displaying the learned Weights.
* **Backward Pass (BP):** Drawn as a Right-to-Left returning arrow displaying the Gradients.
* The UI uses clockwise curved edges to ensure the FP and BP arrows bow elegantly around each other.


* **Variance Heatmapping:** The frontend scans the JSON to find the global maximum standard deviation. It maps the variance of every tensor to a **Blue (low variance) to Red (high variance)** color gradient. Silver/Gray indicates operations without learnable parameters.
* **Interactive Physics Layout:** The frontend enforces a Left-to-Right layout but incorporates a real-time physics engine. Users can drag nodes to unravel dense architectures, and a dedicated UI panel allows for tweaking spring lengths and gravitational repulsion.
* **Skip-Connection Visibility:** Models like ResNet and Transformers use a custom `AddOp` (`nn.Module`) for residual connections, allowing the visualizer to explicitly draw the branching and merging pathways.

---

### Workflow: How to Use It

1. **Generate the Graph Data:**
Run the main script to pass data through your desired model (e.g., the Transformer) and extract the computation graph.
```bash
python main.py

```


*This will save a JSON file (e.g., `0_something.json`) into the `model-jsons/` directory.*
2. **Start the Visualization Server:**
Spin up the FastAPI server to serve the frontend UI.
```bash
python app.py

```


3. **Interact with the Graph:**
Open `http://localhost:8000` in your browser. Use the sidebar dropdown to select your generated JSON file and interact with the color-coded computation graph!