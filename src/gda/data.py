import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from wilds import get_dataset
from wilds.datasets.wilds_dataset import WILDSSubset
from pathlib import Path

# Always GDA_Medical_Imagery/data, no matter which folder you run from.
DATA_DIR = str(Path(__file__).resolve().parents[2] / "data")

def hospital_subset(hospital_id):
    """All patches from a single hospital."""
    # Camelyon17: 96x96 histopathology patches, binary label (tumor / no tumor), 5 hospitals (0-4)
    dataset = get_dataset("camelyon17", root_dir=DATA_DIR, download=True)
    transform = transforms.ToTensor()
    hospitals = dataset.metadata_array[:, 0]  # metadata fields: [hospital, slide, y]
    indices = torch.where(hospitals == hospital_id)[0].numpy()
    return WILDSSubset(dataset, indices, transform)


class Unlabeled(Dataset):
    """Wraps a dataset so it only returns the image (drops label + metadata)."""
    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        x, _, _ = self.ds[idx]
        return x

