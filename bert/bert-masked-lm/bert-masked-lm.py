import torch

def apply_mlm_mask(token_ids: torch.Tensor, mask_positions: torch.Tensor,
                   replace_probs: torch.Tensor, random_tokens: torch.Tensor,
                   mask_token_id: int = 103) -> dict:
    """
    Returns masked_ids and labels as int64 tensors with the shape of token_ids in a dictionary.
    """
    x = token_ids.to(dtype=torch.int64)
    rand_tok = random_tokens.to(dtype=torch.int64)
    selected = mask_positions.to(dtype=torch.bool)
    probs = replace_probs

    use_mask = selected & (probs < 0.8)
    rand_mask = selected & (probs >= 0.8) & (probs <0.9)

    mask_fill = torch.full_like(x, fill_value=int(mask_token_id), dtype=torch.int64)
    mask_ids = torch.where(use_mask, mask_fill, x)
    rand_mask_ids = torch.where(rand_mask, rand_tok, mask_ids)

    labels = torch.where(selected, x, torch.full_like(x, fill_value=-100, dtype=torch.int64))
    return{
        "masked_ids": rand_mask_ids, 
        "labels": labels
    }