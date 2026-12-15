import torch
import torch.nn as nn

class CustomLinear(nn.Module):
    
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.weight = nn.Parameter(
            torch.empty(( out_features, in_features), dtype=torch.float32)
        )
        self.bias = nn.Parameter(
            torch.empty((out_features, ), dtype=torch.float32)
        )


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns a float32 tensor of shape (batch, out_features).
        """
        x = x.to(dtype=torch.float32)
        y = x@self.weight.transpose(1,0)+self.bias
        return y