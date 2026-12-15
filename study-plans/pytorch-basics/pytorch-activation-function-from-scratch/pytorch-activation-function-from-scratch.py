import torch

def activate(x: torch.Tensor, method: str = "relu") -> torch.Tensor:
    """
    Returns a float32 tensor with the same shape as x.
    """

    if method == "relu":
        zeros = torch.zeros_like(x)
        return torch.maximum(x, zeros)
    elif method == "sigmoid":
        x = x.to(dtype=torch.float32)
            
        exp_neg_abs = torch.exp(-torch.abs(x))
        pos = 1.0 / (1.0 + exp_neg_abs)
        neg = exp_neg_abs / (1.0 + exp_neg_abs)
        return torch.where(x >= 0, pos, neg)

    elif method == "tanh":
        exp_neg_two_abs = torch.exp(-2.0 * torch.abs(x))
        magnitude = (1.0 - exp_neg_two_abs) / (1.0 + exp_neg_two_abs)
        return torch.where(x >= 0, magnitude, -magnitude)


    negative_slope = 0.01
    return torch.where(x > 0, x, negative_slope * x)