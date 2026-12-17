import torch

def bert_embeddings(token_ids: torch.Tensor, segment_ids: torch.Tensor,
                    token_embeddings: torch.Tensor, position_embeddings: torch.Tensor,
                    segment_embeddings: torch.Tensor) -> torch.Tensor:
    """
    Returns the BERT input embeddings with shape (B, S, H) and the dtype of token_embeddings.
    """
    input_dtype = token_embeddings.dtype 
    
    token_emb = token_embeddings[token_ids.to(dtype=torch.long)]
    seq_len = token_ids.shape[1]
    pos_emb = position_embeddings[:seq_len].unsqueeze(0)
    segment_emb = segment_embeddings[segment_ids.to(dtype=torch.long)]

    embeddings = (token_emb + pos_emb + segment_emb).to(dtype=input_dtype)
    return embeddings