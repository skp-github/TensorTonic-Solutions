import torch
import torch.nn as nn

def manual_train_step(model: nn.Module, X: torch.Tensor, y: torch.Tensor, criterion: nn.Module, lr: float) -> float:
    """
    Returns the pre-update batch loss as a Python float.
    """
    
    model.zero_grad(set_to_none=True)
    pred = model(X)
    y = y.to(dtype=torch.float32)
    loss = criterion(pred, y)
    loss.backward()

    loss_values = float(loss.detach().item())

    with torch.no_grad() :
        for param in model.parameters():
            if param.requires_grad and param.grad is not None:
                param -= lr * param.grad


    model.zero_grad(set_to_none=True)

    return loss_values
