import numpy as np
import torch
from torch.utils.data import Dataset


# ─────────────────────────────────────────────────────────────
# 1. Malicious client selection
# ─────────────────────────────────────────────────────────────
def get_malicious_clients(num_users, malicious_frac, seed=42):
    """
    Returns a set of client indices that are malicious.
    Example: 5 clients, 0.2 frac -> 1 malicious client
    """
    np.random.seed(seed)
    num_malicious = max(1, int(num_users * malicious_frac))
    return set(np.random.choice(num_users, num_malicious, replace=False).tolist())


# ─────────────────────────────────────────────────────────────
# 2. Backdoor trigger synthesizer  (CIFAR-10: 32x32 RGB)
# ─────────────────────────────────────────────────────────────
class PatternSynthesizer:
    """
    Adds a small white patch in the bottom-right corner of an image.
    Works on normalized tensors [3, 32, 32].
    Value 2.5 is visually distinct after CIFAR-10 normalization.
    Target label = 0 (model always predicts class 0 on triggered images).
    """

    def __init__(self, trigger_size=3, target_label=0):
        self.trigger_size = trigger_size
        self.target_label = target_label

    def add_trigger(self, image: torch.Tensor) -> torch.Tensor:
        """
        image : Tensor [3, 32, 32], already normalized
        returns: poisoned image tensor (same shape)
        """
        img = image.clone()
        img[:, -self.trigger_size:, -self.trigger_size:] = 2.5
        return img

    def poison_batch(self, images: torch.Tensor, labels: torch.Tensor):
        """
        Poison a full batch.
        images : [B, 3, 32, 32]
        labels : [B]
        returns: (poisoned_images, target_labels)
        """
        poisoned = torch.stack([self.add_trigger(img) for img in images])
        targets  = torch.full_like(labels, self.target_label)
        return poisoned, targets


# ─────────────────────────────────────────────────────────────
# 3. BackdoorDataset
#    Wraps any dataset, adds trigger to ALL samples.
#    Used ONLY for ASR evaluation, not for training.
# ─────────────────────────────────────────────────────────────
class BackdoorDataset(Dataset):
    """
    Wraps an existing dataset and applies the backdoor trigger
    to every sample. Labels are set to target_label.
    Use this to build the triggered test loader for ASR measurement.
    """

    def __init__(self, base_dataset, synthesizer: PatternSynthesizer):
        self.base_dataset = base_dataset
        self.synthesizer  = synthesizer

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        item = self.base_dataset[idx]

        # support both (idx, image, label) and (image, label)
        if len(item) == 3:
            original_idx, image, label = item
        else:
            image, label = item
            original_idx = idx

        poisoned_image = self.synthesizer.add_trigger(image)
        poisoned_label = self.synthesizer.target_label

        return original_idx, poisoned_image, poisoned_label