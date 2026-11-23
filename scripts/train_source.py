from gda.data import hospital_subset, Unlabeled, DataLoader
import matplotlib.pyplot as plt
import numpy as np

from torchvision.transforms.functional import to_pil_image
# --- Config ---
SOURCE_HOSPITAL = 0   # labeled
TARGET_HOSPITAL = 2   # unlabeled (WILDS' official test hospital)
BATCH_SIZE = 64


source_ds = hospital_subset(SOURCE_HOSPITAL)            # returns (x, y, metadata)
target_ds = Unlabeled(hospital_subset(TARGET_HOSPITAL))  # returns x only

source_loader = DataLoader(source_ds, batch_size=BATCH_SIZE, shuffle=True)
target_loader = DataLoader(target_ds, batch_size=BATCH_SIZE, shuffle=True)

print(f"Source (hospital {SOURCE_HOSPITAL}, labeled):   {len(source_ds)} patches")
print(f"Target (hospital {TARGET_HOSPITAL}, unlabeled): {len(target_ds)} patches")

example_img, label, something = source_ds[0]

to_pil_image(example_img).show()