import torch
import torch.nn as nn
import math

# 1. Custom Add for Skip Connections (So the visualizer sees it)
class AddOp(nn.Module):
    def forward(self, x, residual):
        return x + residual

# 2. Self-Attention Built from Scratch
class SelfAttention(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        # The core of attention: Linear projections for Q, K, V
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        
        # Final output projection
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        # x shape: (Batch, Seq_Len, Embed_Dim)
        Q = self.q_proj(x)
        K = self.k_proj(x)
        V = self.v_proj(x)

        # Scaled Dot-Product Attention: Softmax(Q * K^T / sqrt(d_k)) * V
        d_k = Q.size(-1)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)
        attn_weights = self.softmax(scores)
        
        context = torch.matmul(attn_weights, V)
        out = self.out_proj(context)
        return out

# 3. Standard Feed-Forward Network
class FeedForward(nn.Module):
    def __init__(self, embed_dim, hidden_dim):
        super().__init__()
        self.fc1 = nn.Linear(embed_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, embed_dim)

    def forward(self, x):
        return self.fc2(self.relu(self.fc1(x)))

# 4. A Single Transformer Block (Attention + FFN + Norms + Residuals)
class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, hidden_dim):
        super().__init__()
        self.attention = SelfAttention(embed_dim)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.add1 = AddOp()
        
        self.ffn = FeedForward(embed_dim, hidden_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.add2 = AddOp()

    def forward(self, x):
        # Sublayer 1: Attention
        attn_out = self.attention(x)
        x = self.add1(x, attn_out)
        x = self.norm1(x)
        
        # Sublayer 2: Feed Forward
        ffn_out = self.ffn(x)
        x = self.add2(x, ffn_out)
        x = self.norm2(x)
        
        return x

# 5. The Full 3-Layer Transformer Model
class SimpleTransformer(nn.Module):
    def __init__(self, embed_dim=16, hidden_dim=32, num_layers=3, num_classes=5):
        super().__init__()
        
        # Stack 3 Transformer Blocks
        self.layers = nn.Sequential(*[
            TransformerBlock(embed_dim, hidden_dim) for _ in range(num_layers)
        ])
        
        # Final classification head
        self.fc_out = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        # Pass through the 3 layers
        x = self.layers(x)
        
        # Global Average Pooling over the sequence length
        # Reduces (Batch, Seq_Len, Embed_Dim) -> (Batch, Embed_Dim)
        x = x.mean(dim=1) 
        
        # Final projection to classes
        x = self.fc_out(x)
        return x

# ==========================================
# Execution Functions
# ==========================================

def create_simple_transformer():
    # Instantiate the 3-layer model
    return SimpleTransformer(embed_dim=16, hidden_dim=32, num_layers=3, num_classes=5)

def create_simple_transformer_ip_op():
    # Dummy input representing a sequence: Batch=1, Sequence_Length=10, Embed_Dim=16
    dummy_input = torch.randn(1, 10, 16)
    
    # Dummy target for 5 classes
    dummy_target = torch.randn(1, 5)
    
    return dummy_input, dummy_target

def perform_fp_bp(model, ip, op):
    # Forward pass
    output = model(ip)
    
    # Compute loss and backward pass
    loss = nn.MSELoss()(output, op)
    loss.backward()