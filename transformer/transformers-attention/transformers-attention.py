import torch
import math 

def scaled_dot_product_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """
    Returns the scaled dot-product attention output.
    """
    d_k = K.shape[-1]
    d_k_sqrt = math.sqrt(d_k)

    qk = Q@K.transpose(-2, -1)
    scores = qk / d_k_sqrt
    
    softmax_scores = torch.softmax(scores, dim=-1)
    
    return softmax_scores@V