import torch
from torch.utils.data import Dataset

class CSVDataset(Dataset):
    def __init__(self, data: list, label_col: int):
        self.data = data
        self.label_col = label_col
    def __len__(self) -> int:
        """
        Returns the number of rows.
        """
        return len(self.data)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns (features, label) as float32 tensors of shapes (D,) and (1,).
        """
        rows = self.data[idx]
        n_cols = len(rows)
        label_index = self.label_col
        features = [rows[i] for i in range(n_cols) if i!=label_index]
        labels = rows[label_index]

        if len(features) == 0:
            feature_tensor = torch.empty(0, dtype=torch.float32)
        else:
            feature_tensor = torch.tensor(features, dtype=torch.float32)

        labels = torch.tensor([labels], dtype=torch.float32)

        return feature_tensor, labels
            
        
