import torch
import torch.nn.functional as F

def layer_norm(x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Returns x normalized over the last dimension, then scaled by gamma and shifted by beta, with the shape and dtype of x.
    """
    input_dtype = x.dtype 
    mean = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, keepdim=True, unbiased=False)

    x_norm = (x - mean) / torch.sqrt(var+eps)
    output = gamma * x_norm + beta
    
    return output.to(input_dtype)
    

def multi_head_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor,
                         W_q: torch.Tensor, W_k: torch.Tensor, W_v: torch.Tensor,
                         W_o: torch.Tensor, num_heads: int) -> torch.Tensor:
    """
    Returns the multi-head attention output with shape (batch, query_length, d_model) and the dtype of Q.
    """
    batch_size, query_length, d_model = Q.shape
    key_length = K.shape[1]

    # Dimension of each head
    d_k = d_model // num_heads

    # 1. Project Q, K, V (exactly once)
    Q = Q @ W_q
    K = K @ W_k
    V = V @ W_v

    # 2. Split the last dimension into multiple heads
    Q = Q.reshape(batch_size, query_length, num_heads, d_k)
    K = K.reshape(batch_size, key_length, num_heads, d_k)
    V = V.reshape(batch_size, key_length, num_heads, d_k)

    # 3. Move the heads dimension before the sequence dimension
    Q = Q.transpose(1, 2)
    K = K.transpose(1, 2)
    V = V.transpose(1, 2)

    # 4. Scaled dot-product attention
    scores = Q @ K.transpose(-2, -1)
    scores = scores / math.sqrt(d_k)

    attention_weights = torch.softmax(scores, dim=-1)

    head_outputs = attention_weights @ V

    # 5. Move heads back next to the feature dimension
    head_outputs = head_outputs.transpose(1, 2)

    # 6. Concatenate all heads
    head_outputs = head_outputs.reshape(
        batch_size, query_length, d_model
    )

    # 7. Final output projection
    output = head_outputs @ W_o

    # Return the dtype of the original Q
    return output.to(dtype=Q.dtype)

def feed_forward(x: torch.Tensor, W1: torch.Tensor, b1: torch.Tensor,
                 W2: torch.Tensor, b2: torch.Tensor) -> torch.Tensor:
    """
    Returns the position-wise feed-forward output with the shape and dtype of x.
    """
    input_dtype = x.dtype
    hidden = x@W1 + b1
    hidden = F.relu(hidden)
    out = hidden @ W2 + b2
    return out.to(input_dtype)

def encoder_block(x: torch.Tensor, W_q: torch.Tensor, W_k: torch.Tensor, W_v: torch.Tensor,
                  W_o: torch.Tensor, W1: torch.Tensor, b1: torch.Tensor,
                  W2: torch.Tensor, b2: torch.Tensor, gamma1: torch.Tensor,
                  beta1: torch.Tensor, gamma2: torch.Tensor, beta2: torch.Tensor,
                  num_heads: int) -> torch.Tensor:
    """
    Returns the post-normalized Transformer encoder states with the shape and dtype of x.
    """
    input_dtype = x.dtype
    mha = multi_head_attention(x, x, x, W_q, W_k, W_v, W_o, num_heads)
    z = layer_norm(x+mha, gamma1, beta1)
    ffn = feed_forward(z, W1, b1, W2, b2)
    y = layer_norm(z+ffn, gamma2, beta2)
    return y.to(input_dtype)