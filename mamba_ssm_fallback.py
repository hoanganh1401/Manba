# Simple fallback implementations for missing mamba_ssm modules

import torch
import torch.nn as nn
from dataclasses import dataclass

@dataclass
class MambaConfig:
    """Fallback config for Mamba"""
    d_model: int = 768
    n_layer: int = 24
    vocab_size: int = 50277
    ssm_cfg: dict = None
    attn_layer_idx: list = None
    attn_cfg: dict = None
    rms_norm: bool = True
    residual_in_fp32: bool = True
    fused_add_norm: bool = True
    pad_vocab_size_multiple: int = 8
    tie_embeddings: bool = True

class MHA(nn.Module):
    """Fallback Multi-Head Attention"""
    def __init__(self, embed_dim, num_heads=8):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.attention = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
    
    def forward(self, x, *args, **kwargs):
        return self.attention(x, x, x)[0]

class GatedMLP(nn.Module):
    """Fallback Gated MLP"""
    def __init__(self, d_model, d_intermediate=None):
        super().__init__()
        if d_intermediate is None:
            d_intermediate = d_model * 4
        self.fc1 = nn.Linear(d_model, d_intermediate)
        self.fc2 = nn.Linear(d_model, d_intermediate) 
        self.out_proj = nn.Linear(d_intermediate, d_model)
        self.act = nn.SiLU()
    
    def forward(self, x):
        gate = self.act(self.fc1(x))
        hidden = self.fc2(x)
        return self.out_proj(gate * hidden)

class GenerationMixin:
    """Fallback generation mixin"""
    def generate(self, *args, **kwargs):
        raise NotImplementedError("Generation not implemented in fallback")

def load_config_hf(*args, **kwargs):
    """Fallback config loader"""
    return MambaConfig()

def load_state_dict_hf(*args, **kwargs):
    """Fallback state dict loader"""
    return {}

class Block(nn.Module):
    """Fallback Block implementation"""
    def __init__(self, d_model, mixer_cls=None, mlp_cls=None, norm_cls=nn.LayerNorm, 
                 fused_add_norm=False, residual_in_fp32=False, *args, **kwargs):
        super().__init__()
        self.fused_add_norm = fused_add_norm
        self.residual_in_fp32 = residual_in_fp32
        self.norm = norm_cls(d_model) if norm_cls is not None else nn.LayerNorm(d_model)
        
        if mixer_cls is None:
            self.mixer = nn.Identity()
        else:
            self.mixer = mixer_cls(d_model)
            
        if mlp_cls is not None and mlp_cls != nn.Identity:
            self.mlp = mlp_cls()
        else:
            self.mlp = None
    
    def forward(self, x, residual=None, inference_params=None, **kwargs):
        if residual is None:
            residual = x
        if self.residual_in_fp32:
            residual = residual.to(torch.float32)
            
        x = self.norm(x)
        
        # Call mixer with appropriate arguments
        try:
            # Try calling with inference_params
            x = self.mixer(x, inference_params=inference_params)
        except TypeError:
            try:
                # Try calling with just x
                x = self.mixer(x)
            except TypeError:
                # Fallback to identity if mixer call fails
                pass
        
        if self.mlp is not None:
            x = x + self.mlp(x)
            
        return x + residual, residual

class Mamba2(nn.Module):
    """Fallback Mamba2 implementation"""
    def __init__(self, d_model, *args, **kwargs):
        super().__init__()
        self.d_model = d_model
        self.linear = nn.Linear(d_model, d_model)
    
    def forward(self, x, *args, **kwargs):
        return self.linear(x)

# Fallback functions for missing ops
def selective_scan_fn(*args, **kwargs):
    """Fallback selective scan"""
    x = args[0] if args else None
    if x is None:
        raise ValueError("selective_scan_fn fallback needs input tensor")
    return x

def mamba_inner_fn(*args, **kwargs):
    """Fallback mamba inner function"""
    x = args[0] if args else None
    if x is None:
        raise ValueError("mamba_inner_fn fallback needs input tensor")
    return x

def mamba_chunk_scan_combined(*args, **kwargs):
    """Fallback mamba chunk scan"""
    x = args[0] if args else None
    if x is None:
        raise ValueError("mamba_chunk_scan_combined fallback needs input tensor")
    return x, None

def mamba_split_conv1d_scan_combined(*args, **kwargs):
    """Fallback split conv1d scan"""
    x = args[0] if args else None
    if x is None:
        raise ValueError("mamba_split_conv1d_scan_combined fallback needs input tensor")
    return x

# Triton fallbacks
RMSNorm = None
layer_norm_fn = None
rms_norm_fn = None
RMSNormGated = None
LayerNorm = None
selective_state_update = None