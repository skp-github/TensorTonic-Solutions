import torch

def softmax(logits: torch.Tensor) -> torch.Tensor:
    """
    Returns a float32 probability tensor with the same shape as logits.
    """
    z = logits.to(dtype=torch.float32)
    max_z = torch.amax(z, dim=-1, keepdim=True)
    shifted_z = z - max_z 
    exp_scores = torch.exp(shifted_z)
    deno = torch.sum(exp_scores, dim=-1, keepdim=True)
    return exp_scores/deno
    
