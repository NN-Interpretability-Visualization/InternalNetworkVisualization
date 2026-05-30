
import torch
import torch.nn as nn
import logging

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

from utils.graph_gen import ModelGraphVisualizer
from models.simple_resnet import MiniResNet, create_simple_resnet_ip_op, perform_fp_bp 
from models.simple_mlp import SimpleMLP, create_simple_mlp_ip_op
from models.simple_transf import SimpleTransformer, create_simple_transformer_ip_op, perform_fp_bp





# logger.info("Testing Simple MLP Model Visualization")
# model = SimpleMLP()
# logger.info("Creating input and output tensors for Simple MLP")
# ip, op = create_simple_mlp_ip_op()
# logger.info("Extracting computation graph for Simple MLP")
# extractor = ModelGraphVisualizer(model, mode='BP', save_dir='model-jsons', extract_raw_tensors=False)
# logger.info("Performing forward and backward pass for Simple MLP")
# perform_fp_bp(model, ip, op)
# logger.info("Exporting computation graph for Simple MLP")
# json_path = extractor.export_graph()
# logger.info(f"Computation graph for Simple MLP saved to {json_path}")
# extractor.remove_hooks()



# logger.info("Testing Simple ResNet Model Visualization")
# model = MiniResNet()
# logger.info("Creating input and output tensors for Simple ResNet")
# ip, op = create_simple_resnet_ip_op()
# logger.info("Extracting computation graph for Simple ResNet")
# extractor = ModelGraphVisualizer(model, mode='BP', save_dir='model-jsons', extract_raw_tensors=False)
# logger.info("Performing forward and backward pass for Simple ResNet")
# perform_fp_bp(model, ip, op)
# logger.info("Exporting computation graph for Simple ResNet")
# json_path = extractor.export_graph()
# logger.info(f"Computation graph for Simple ResNet saved to {json_path}")
# extractor.remove_hooks()


logger.info("Testing Simple Transformer Model Visualization")
model = SimpleTransformer()
logger.info("Creating input and output tensors for Simple Transformer")
ip, op = create_simple_transformer_ip_op()
logger.info("Extracting computation graph for Simple Transformer")
extractor = ModelGraphVisualizer(model, mode='BP', save_dir='model-jsons', extract_raw_tensors=False)
logger.info("Performing forward and backward pass for Simple Transformer")
perform_fp_bp(model, ip, op)
logger.info("Exporting computation graph for Simple Transformer")
json_path = extractor.export_graph()
logger.info(f"Computation graph for Simple Transformer saved to {json_path}")
extractor.remove_hooks()