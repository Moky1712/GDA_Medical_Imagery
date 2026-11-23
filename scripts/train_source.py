import os

import torch.nn as nn
import torch

from gda.data import hospital_subset, Unlabeled
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
import numpy as np

from torchvision.transforms.functional import to_pil_image

from gda.models import gda_classifier

SOURCE_HOSPITAL = 0   # labeled
TARGET_HOSPITAL = 2   # unlabeled (WILDS' official test hospital)
BATCH_SIZE = 512
Epochs = 5

Device = "cuda" if torch.cuda.is_available() else "cpu"


def main():
    source_ds = hospital_subset(SOURCE_HOSPITAL)            # returns (x, y, metadata)
    source_train_ds, source_val_ds = torch.utils.data.random_split(source_ds, [int(len(source_ds) * 0.8), len(source_ds) - int(len(source_ds) * 0.8)])
    target_ds = Unlabeled(hospital_subset(TARGET_HOSPITAL))  # returns x only

    num_workers = 4
    source_loader_train = DataLoader(source_train_ds, batch_size=BATCH_SIZE, shuffle=True,
                                     num_workers=num_workers, persistent_workers=num_workers > 0,
                                     pin_memory=True, timeout=300)  # raise instead of hanging forever
    source_loader_val = DataLoader(source_val_ds, batch_size=BATCH_SIZE, shuffle=False,
                                   num_workers=2, persistent_workers=False, pin_memory=True, timeout=300)
    
    #target_loader = DataLoader(target_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=num_workers, persistent_workers=num_workers > 0)

    #print(f"Source (hospital {SOURCE_HOSPITAL}, labeled):   {len(source_ds)} patches")
    #print(f"Target (hospital {TARGET_HOSPITAL}, unlabeled): {len(target_ds)} patches")

    #example_img = target_ds[2]

    #to_pil_image(example_img).show()

    source_classifier = gda_classifier()
    source_classifier.to(Device)
    print(torch.cuda.is_available(), torch.version.cuda, next(source_classifier.parameters()).device)
    dummy_input = torch.randn(1, 3, 96, 96).to(Device)

    with torch.no_grad():
        dummy_output = source_classifier(dummy_input)

    optimizer = torch.optim.Adam(source_classifier.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
    criterion = nn.BCELoss()
    loss_history = []
    for epoch in range(Epochs):
        print(f"Epoch {epoch + 1}/{Epochs}")
        for i, (x, y, _) in enumerate(source_loader_train):
            x, y = x.to(Device), y.to(Device)
            y_pred = source_classifier(x)
            loss = criterion(y_pred, y.float().unsqueeze(1))
            loss_history.append(loss.item())
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            if i % 50 == 0:
                print(f"Batch {i}: x.shape = {x.shape}, y.shape = {y.shape}, loss = {loss.item()}")
        scheduler.step()
        source_classifier.eval()
        val_loss_sum, val_correct, val_count = 0.0, 0, 0
        with torch.no_grad():
            for x_val, y_val, _ in source_loader_val:
                x_val = x_val.to(Device)
                y_val = y_val.to(Device).float().unsqueeze(1)
                y_val_pred = source_classifier(x_val)
                val_loss_sum += criterion(y_val_pred, y_val).item() * len(y_val)
                val_correct += ((y_val_pred > 0.5).float() == y_val).sum().item()
                val_count += len(y_val)
        source_classifier.train()
        print(f"Validation accuracy: {val_correct / val_count * 100:.2f}%")
        print(f"Validation loss: {val_loss_sum / val_count}")


    torch.save(source_classifier.state_dict(), "model_weights.pth")
    plt.plot(loss_history)
    plt.title("Training Loss")
    plt.xlabel("Batch")
    plt.ylabel("Loss")
    plt.show()


if __name__ == "__main__":
    main()
