import torch

def ticket_probabilities(logits: torch.Tensor) -> torch.Tensor:
    """
    Returns department probabilities for each ticket.
    """
    scores = logits.to(dtype=torch.float32)
    shifted = scores - scores.max(dim=-1, keepdim=True).values
    weights = torch.exp(shifted)
    totals = weights.sum(dim=-1, keepdim=True)
    return weights/totals
