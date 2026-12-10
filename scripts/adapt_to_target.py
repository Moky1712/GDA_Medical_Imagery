from gda.get_domains import get_domains
from gda.data import hospital_subset, Unlabeled
from gda.models import gda_classifier
import copy
import torch
import numpy as np

def get_labels_from_model(model, dataloader, device, keep_ratio=0.5):
    model.eval()
    with torch.no_grad():
        outputs = torch.cat([model.classifier(z.to(device)).view(-1) for z in dataloader])
    thr = outputs.median()                 # split so that half are labelled tumor
    preds = (outputs > thr).float()
    conf = (outputs - thr).abs()
    n_per_class = int(round(keep_ratio * len(outputs) / 2))
    keep = []
    for c in (0.0, 1.0):
        idx = torch.where(preds == c)[0]
        keep.append(idx[torch.topk(conf[idx], min(n_per_class, len(idx))).indices])
    indexes = torch.cat(keep)
    print(f"  head tumor share (thr 0.5): {(outputs > 0.5).float().mean():.2f}  kept: {len(indexes)}")
    return preds[indexes], indexes

def adapt_to_target(source_hospital, target_hospital,weights_path,lr=1e-3, K=100, epochs=10, keep_ratio=0.5, final_keep_ratio=1.0, ot_method="emd", domains_per_teacher_update=1):
    """Teacher-student gradual domain adaptation.

    The teacher (frozen) pseudo-labels each intermediate domain and the student is trained
    on those labels. Every `domains_per_teacher_update` intermediate domains, the student's
    weights are copied into the teacher. With domains_per_teacher_update=1 this matches
    classic gradual self-training.

    The fraction of most-confident pseudo-labels kept grows linearly from `keep_ratio`
    on the first intermediate domain to `final_keep_ratio` on the last one.
    """
    if domains_per_teacher_update < 1:
        raise ValueError("domains_per_teacher_update must be >= 1")
    if not (0 < keep_ratio <= 1 and 0 < final_keep_ratio <= 1):
        raise ValueError("keep_ratio and final_keep_ratio must be in (0, 1]")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    student = gda_classifier().to(device)
    student.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    for p in student.encoder.parameters():
        p.requires_grad = False

    teacher = copy.deepcopy(student)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    source_train_set, source_val_set = torch.utils.data.random_split(hospital_subset(source_hospital), [int(0.8 * len(hospital_subset(source_hospital))), len(hospital_subset(source_hospital)) - int(0.8 * len(hospital_subset(source_hospital)))])
    target_train_set, target_val_set = torch.utils.data.random_split(hospital_subset(target_hospital), [int(0.8 * len(hospital_subset(target_hospital))), len(hospital_subset(target_hospital)) - int(0.8 * len(hospital_subset(target_hospital)))])

    source_trainloader = torch.utils.data.DataLoader(source_train_set, batch_size=32, shuffle=False)
    target_trainloader = torch.utils.data.DataLoader(target_train_set, batch_size=32, shuffle=False)

    source_valloader = torch.utils.data.DataLoader(source_val_set, batch_size=32, shuffle=False)
    target_valloader = torch.utils.data.DataLoader(target_val_set, batch_size=32, shuffle=False)
    domains = get_domains(teacher, source_trainloader, target_trainloader, device, K=K, ot_method=ot_method)

    source_acc_history= []
    target_acc_history = []

    n_domains = K
    for k, domain in enumerate(domains):
        domain = domain.to(device)
        cache_path=f"../cache/domains_{source_hospital}_to_{target_hospital}.pt"
        # Keep ratio grows linearly across the intermediate domains
        t = k / (n_domains - 1) if n_domains > 1 else 1.0
        current_keep_ratio = keep_ratio + t * (final_keep_ratio - keep_ratio)
        print(f"Intermediate domain {k}: keep_ratio = {current_keep_ratio:.3f}")
        # Create a new dataset for the intermediate domain
        # Pseudo-labels always come from the (frozen) teacher
        pseudo_labels, indexes = get_labels_from_model(teacher, torch.utils.data.DataLoader(domain, batch_size=512, shuffle=False), device, current_keep_ratio)
        # pseudo_labels is already a tensor; domain holds encoder embeddings (N, 256)
        intermediate_dataset = torch.utils.data.TensorDataset(domain[indexes], pseudo_labels)
        intermediate_loader = torch.utils.data.DataLoader(intermediate_dataset, batch_size=512, shuffle=True)

        print(f"Training student on intermediate domain {k}/{K-1} with {len(intermediate_dataset)} samples.")

    
        # Encoder is frozen and the domains live in embedding space, so we train the student's classifier head
        optimizer = torch.optim.Adam(student.classifier.parameters(), lr=lr)
        criterion = torch.nn.BCELoss()  # classifier already ends with Sigmoid

        student.train()
        for epoch in range(epochs):
            for features, labels in intermediate_loader:
                features, labels = features.to(device), labels.to(device).float()
                optimizer.zero_grad()
                outputs = student.classifier(features).squeeze(1)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

        # Copy the student into the teacher every `domains_per_teacher_update` domains
        if (k + 1) % domains_per_teacher_update == 0:
            teacher.load_state_dict(student.state_dict())
            teacher.eval()
            print(f"Teacher updated from student after intermediate domain {k+1}.")

        student.eval()
        with torch.no_grad():
            accuracies = []
            for features, labels, _ in target_valloader:
                features, labels = features.to(device), labels.to(device).float()
                outputs = student(features).squeeze(1)
                loss = criterion(outputs, labels)
                accuracy = ((outputs > 0.5).float() == labels).float().mean()
                accuracies.append(accuracy.item())
            target_acc_history.append(np.mean(accuracies))
        print(f"Validation Loss on target domain after training on intermediate domain {k+1}: {loss.item()}")
        print(f"Validation Accuracy on target domain after training on intermediate domain {k+1}: {np.mean(accuracies):.4f}")

        with torch.no_grad():
            accuracies = []
            for features, labels, _ in source_valloader:
                features, labels = features.to(device), labels.to(device).float()
                outputs = student(features).squeeze(1)
                loss = criterion(outputs, labels)
                accuracy = ((outputs > 0.5).float() == labels).float().mean()
                accuracies.append(accuracy.item())
            source_acc_history.append(np.mean(accuracies))
        print(f"Validation Loss on source domain after training on intermediate domain {k+1}: {loss.item()}")
        print(f"Validation Accuracy on source domain after training on intermediate domain {k+1}: {np.mean(accuracies):.4f}")
        torch.save(student.state_dict(), f"model_weights_after_intermediate_{k+1}.pth")

    torch.save(student.state_dict(), f"final_model_weights.pth")
    return student, source_acc_history, target_acc_history