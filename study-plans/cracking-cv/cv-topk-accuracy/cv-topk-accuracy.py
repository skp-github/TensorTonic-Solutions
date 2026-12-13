import torch

def topk_accuracy(logits: list, targets: list, k: int) -> float:
    """
    Returns the top-k accuracy as a float. Rounding to 4 decimals is optional.
    """
    logits = torch.tensor(logits, dtype=torch.float32)
    targets = torch.tensor(targets, dtype=torch.long)

    top_k = torch.argsort(
        logits, 
        dim=1, 
        descending=True, 
        stable=True
    )[:, :k]

    matched_classes = (top_k == targets.unsqueeze(1)).any(dim=1)

    return matched_classes.float().mean().item()