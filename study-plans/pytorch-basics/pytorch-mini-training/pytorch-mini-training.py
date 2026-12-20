import torch
import torch.nn as nn

def train_epoch(model: nn.Module, dataloader: torch.utils.data.DataLoader, criterion: nn.Module, optimizer: torch.optim.Optimizer) -> float:
    """
    Returns the mean batch loss as a Python float.
    """
    batch_count = 0 
    loss_value_list = []
    model.train()
    for input, true in dataloader:
        optimizer.zero_grad(set_to_none=True)
        pred = model(input)
        loss = criterion(pred, true)
        loss.backward()
        loss_value = float(loss.detach().item())
        loss_value_list.append(loss_value)
        batch_count += 1
        optimizer.step()

    return sum(loss_value_list) / batch_count
    
        
