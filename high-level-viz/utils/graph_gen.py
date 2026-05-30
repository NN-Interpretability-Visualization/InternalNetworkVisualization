import os
import json
import torch

# ==========================================
# 1. PyTorch Topological Graph Extractor
# ==========================================
class ModelGraphVisualizer:
    """
    Extracts a computation graph from a PyTorch model.
    Tracks tensor memory IDs to perfectly map branching and skip connections.
    """
    def __init__(self, model, mode='FP', save_dir='model', start_idx=0, end_idx=None, extract_raw_tensors=False):
        self.model = model
        self.mode = mode.upper()
        self.save_dir = save_dir
        self.start_idx = start_idx
        self.end_idx = end_idx
        self.extract_raw = extract_raw_tensors
        
        self.hooks = []
        
        # We now use dictionaries to deduplicate Nodes (Tensors) and Edges (Operations)
        self.nodes_dict = {}
        self.edges_dict = {}
        
        os.makedirs(self.save_dir, exist_ok=True)
        self._register_hooks()

    def _tensor_to_serializable(self, tensor):
        if tensor is None: return None
        if isinstance(tensor, tuple): tensor = tensor[0] 
            
        if not isinstance(tensor, torch.Tensor): return str(tensor)

        if self.extract_raw:
            return tensor.detach().cpu().numpy().tolist()
        else:
            return {
                "shape": list(tensor.shape),
                "mean": round(tensor.mean().item(), 4) if tensor.numel() > 0 and tensor.is_floating_point() else None,
                "std": round(tensor.std().item(), 4) if tensor.numel() > 1 and tensor.is_floating_point() else None,
            }

    def _get_fwd_hook(self, layer_name, layer_idx):
        def hook(module, inputs, output):
            if self.end_idx is not None and layer_idx > self.end_idx: return
            if layer_idx < self.start_idx: return

            # 1. Process Output Tensor (Target Node)
            out_tensor = output[0] if isinstance(output, tuple) else output
            out_id = str(id(out_tensor))
            
            if out_id not in self.nodes_dict:
                self.nodes_dict[out_id] = {
                    "id": out_id,
                    # Name captures the producing layer for easier inspection.
                    "name": f"{layer_name}:out",
                    "label": f"Tensor\n{list(out_tensor.shape)}",
                    "type": "activation",
                    "data": self._tensor_to_serializable(out_tensor)
                }

            # 2. Process Input Tensors (Source Nodes)
            if not isinstance(inputs, tuple):
                inputs = (inputs,)
            
            weight = getattr(module, 'weight', None)
            
            for idx, in_tensor in enumerate(inputs):
                if not isinstance(in_tensor, torch.Tensor): continue
                
                in_id = str(id(in_tensor))
                
                if in_id not in self.nodes_dict:
                    self.nodes_dict[in_id] = {
                        "id": in_id,
                        # Name captures the consuming layer and input slot.
                        "name": f"{layer_name}:in{idx}",
                        "label": f"Tensor\n{list(in_tensor.shape)}",
                        "type": "activation",
                        "data": self._tensor_to_serializable(in_tensor)
                    }
                
                # If a module takes multiple inputs (like AddOp), we create multiple edges merging into it
                edge_id = layer_name if len(inputs) == 1 else f"{layer_name}_in{idx}"
                
                self.edges_dict[edge_id] = {
                    "source": in_id,
                    "target": out_id,
                    "layer_name": layer_name,
                    # Only attach weight stats to the primary edge to prevent duplicates
                    "edge_weight1_fwd": self._tensor_to_serializable(weight) if idx == 0 else None,
                    "edge_weight2_bwd": None
                }
                
        return hook

    def _get_bwd_hook(self, layer_name, layer_idx):
        def hook(module, grad_input, grad_output):
            if self.end_idx is not None and layer_idx > self.end_idx: return
            if layer_idx < self.start_idx: return

            weight_grad = None
            if hasattr(module, 'weight') and module.weight is not None and module.weight.grad is not None:
                weight_grad = module.weight.grad
            
            if weight_grad is None and grad_output is not None:
                weight_grad = grad_output[0] if isinstance(grad_output, tuple) else grad_output
            
            # Find the corresponding edge and attach the backward gradient data
            for edge_id, edge_data in self.edges_dict.items():
                if edge_data["layer_name"] == layer_name:
                    edge_data["edge_weight2_bwd"] = self._tensor_to_serializable(weight_grad)
                    
        return hook

    def _register_hooks(self):
        layer_idx = 0
        for name, module in self.model.named_modules():
            if len(list(module.children())) == 0: # Leaf nodes only
                clean_name = name if name else f"layer_{layer_idx}"
                
                self.hooks.append(module.register_forward_hook(self._get_fwd_hook(clean_name, layer_idx)))
                if self.mode == 'BP':
                    self.hooks.append(module.register_full_backward_hook(self._get_bwd_hook(clean_name, layer_idx)))
                
                layer_idx += 1
                
        if self.end_idx is None:
            self.end_idx = layer_idx - 1

    def remove_hooks(self):
        for hook in self.hooks: hook.remove()
        self.hooks = []

    def export_graph(self):
        """
        Export the captured graph to JSON.

        JSON schema (conceptual):
        {
            "metadata": {"mode": "FP|BP", "start_idx": int, "end_idx": int},
            "nodes": [
                {
                    "id": str,
                    "name": str,
                    "label": str,
                    "type": "activation",
                    "data": {"shape": [int], "mean": float|null, "std": float|null}
                        | [[...]]
                        | null
                }
            ],
            "edges": [
                {
                    "source": str,
                    "target": str,
                    "layer_name": str,
                    "edge_weight1_fwd": {"shape": [int], "mean": float|null, "std": float|null}
                        | [[...]]
                        | null,
                    "edge_weight2_bwd": {"shape": [int], "mean": float|null, "std": float|null}
                        | [[...]]
                        | null
                }
            ]
        }
        """
        # Convert dictionary values to lists for JSON serialization
        graph_json = {
            "metadata": {"mode": self.mode, "start_idx": self.start_idx, "end_idx": self.end_idx},
            "nodes": list(self.nodes_dict.values()),
            "edges": list(self.edges_dict.values())
        }

        filename = f"{self.start_idx}_{self.end_idx}.json"
        filepath = os.path.join(self.save_dir, filename)
        
        with open(filepath, 'w') as f:
            json.dump(graph_json, f, indent=4)
            
        print(f"[Extractor] Topological Graph saved to {filepath}")
        return filepath