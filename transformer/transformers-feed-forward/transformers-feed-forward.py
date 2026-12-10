import torch
import torch.nn.functional as F

def feed_forward(x: torch.Tensor, W1: torch.Tensor, b1: torch.Tensor,
                 W2: torch.Tensor, b2: torch.Tensor) -> torch.Tensor:
    """
    Returns the position-wise feed-forward output with the shape and dtype of x.
    """

    input_dtype = x.dtype

    hidden = x@W1 + b1
    activation = F.relu(hidden)
    output = activation @ W2 + b2

    return output.to(input_dtype)
