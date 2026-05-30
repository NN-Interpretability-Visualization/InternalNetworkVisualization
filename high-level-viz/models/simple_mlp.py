
import torch
import torch.nn as nn

# 1. Define a standard multi-layer network
class SimpleMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(10, 20)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(20, 20)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(20, 5)

    def forward(self, x):
        x = self.relu1(self.fc1(x))
        x = self.relu2(self.fc2(x))
        x = self.fc3(x)
        return x


def create_simple_mlp():
    return SimpleMLP()

def perform_fp_bp(model, ip, op):
    # Forward pass
    output = model(ip)
    
    # Compute loss and backward pass
    loss = nn.MSELoss()(output, op)
    loss.backward()

def create_simple_mlp_ip_op():
    dummy_input = torch.randn(1, 10)
    dummy_target = torch.randn(1, 5)
    return dummy_input, dummy_target