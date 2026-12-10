import torch
import math

def multi_head_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
                         W_q: torch.Tensor, W_k: torch.Tensor, W_v: torch.Tensor,
                         W_o: torch.Tensor, num_heads: int) -> torch.Tensor:
    """
    Returns the multi-head attention output with shape (batch, query_length, d_model) and the dtype of Q.
    """

    batch_size, query_length, d_model = Q.shape

    key_length = K.shape[1]

    d_k = d_model // num_heads

    Q = Q@W_q
    K = K@W_k
    V = V@W_v

    Q = Q.reshape(batch_size, query_length, num_heads, d_k)
    K = K.reshape(batch_size, key_length, num_heads, d_k)
    V = V.reshape(batch_size, key_length, num_heads, d_k)

    Q = Q.transpose(1, 2)
    V = V.transpose(1, 2)
    K = K.transpose(1, 2)

    scores = Q@K.transpose(-2, -1)

    scores = scores / math.sqrt(d_k)

    head_outputs = torch.softmax(scores, dim=-1) @ V

    head_outputs = head_outputs.transpose(1, 2)

    head_outputs = head_outputs.reshape(
        batch_size, query_length, d_model
    )

    output = head_outputs @ W_o

    return output.to(dtype=Q.dtype)

    
    


    

    

    
    