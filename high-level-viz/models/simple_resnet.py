
import torch.nn as nn
import torch

# 1. Create a custom Module for Addition so our visualizer can "see" it!
class AddOp(nn.Module):
    def forward(self, x, residual):
        return x + residual

# 2. Define a standard Residual Block
class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.relu1 = nn.ReLU()
        
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)
        
        self.add = AddOp() # <--- Our custom add module!
        self.relu2 = nn.ReLU()

    def forward(self, x):
        residual = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu1(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        out = self.add(out, residual)
        out = self.relu2(out)
        return out

# 3. Build a Mini ResNet Model (e.g., for 28x28 grayscale images like MNIST)
class MiniResNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_in = nn.Conv2d(1, 8, kernel_size=3, padding=1)
        self.relu_in = nn.ReLU()
        
        self.layer1 = ResidualBlock(8)
        
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(8 * 28 * 28, 10)

    def forward(self, x):
        x = self.conv_in(x)
        x = self.relu_in(x)
        
        x = self.layer1(x)
        
        x = self.flatten(x)
        x = self.fc(x)
        return x
    


def create_simple_resnet():
    return MiniResNet()

def perform_fp_bp(model, ip, op):
    # Forward pass
    output = model(ip)
    
    # Compute loss and backward pass
    loss = nn.MSELoss()(output, op)
    loss.backward()

def create_simple_resnet_ip_op():
    # Dummy input: Batch=1, Channels=1, Height=28, Width=28
    dummy_input = torch.randn(1, 1, 28, 28)
    dummy_target = torch.randn(1, 10)
    return dummy_input, dummy_target