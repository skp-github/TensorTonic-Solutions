import torch

def positional_encoding(seq_length: int, d_model: int) -> torch.Tensor:
    """
    Returns the sinusoidal position matrix as a tensor with shape (seq_length, d_model) and dtype float32 or float64.
    """
    pe = torch.zeros(seq_length, d_model)

    for pos in range(seq_length):
        for i in range(d_model):
            angle = pos / (10000**((2*(i//2)) /d_model))

            if i%2==0:
                pe[pos, i] = torch.sin(torch.tensor(angle))
            else:
                pe[pos, i] = torch.cos(torch.tensor(angle))

    return pe