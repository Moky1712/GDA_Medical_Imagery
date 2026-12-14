from gda.get_domains import get_domains, get_embeddings
from gda.data import hospital_subset, Unlabeled
from gda.models import gda_classifier
import copy
import torch
import numpy as np

def get_labels_from_model(model, dataloader, device, keep_ratio=0.5, median_threshold=True):
    """Pseudo-label the embeddings in `dataloader` with the model's classifier head.

    median_threshold=True: threshold at the median output, so half the samples are
    labelled tumor, then keep the `keep_ratio` most confident (class-balanced).
    median_threshold=False: threshold at 0.5 as usual, then keep the same number of the
    most confident samples from each predicted class, so the kept set is 50/50. If one
    class has fewer predictions than requested, both classes are capped at that size.
    """
    model.eval()
    with torch.no_grad():
        outputs = torch.cat([model.classifier(z.to(device)).view(-1) for z in dataloader])
    thr = outputs.median() if median_threshold else torch.tensor(0.5, device=outputs.device)
    preds = (outputs > thr).float()
    conf = (outputs - thr).abs()
    n_per_class = int(round(keep_ratio * len(outputs) / 2))
    if not median_threshold:
        n_per_class = min(n_per_class, int((preds == 0).sum()), int((preds == 1).sum()))
    keep = []
    for c in (0.0, 1.0):
        idx = torch.where(preds == c)[0]
        keep.append(idx[torch.topk(conf[idx], min(n_per_class, len(idx))).indices])
    indexes = torch.cat(keep)
    print(f"  head tumor share (thr 0.5): {(outputs > 0.5).float().mean():.2f}  kept: {len(indexes)}")
    return preds[indexes], indexes

def adapt_to_target(source_hospital, target_hospital,weights_path,lr=1e-3, K=100, epochs=10, keep_ratio=0.5, final_keep_ratio=1.0, ot_method="emd", domains_per_teacher_update=1, final_epochs=None, median_threshold=True):
    """Teacher-student gradual domain adaptation.

    The teacher (frozen) pseudo-labels each intermediate domain and the student is trained
    on those labels. Every `domains_per_teacher_update` intermediate domains, the student's
    weights are copied into the teacher. With domains_per_teacher_update=1 this matches
    classic gradual self-training.

    The fraction of most-confident pseudo-labels kept grows linearly from `keep_ratio`
    on the first intermediate domain to `final_keep_ratio` on the last one.

    The number of training epochs per domain grows linearly (rounded) from `epochs` on the
    first intermediate domain to `final_epochs` on the last one. With final_epochs=None
    every domain is trained for `epochs` epochs.

    median_threshold selects how pseudo-labels are made (see get_labels_from_model):
    True splits at the median output, False thresholds at 0.5 and keeps a 50/50 subset.
    """
    if domains_per_teacher_update < 1:
        raise ValueError("domains_per_teacher_update must be >= 1")
    if final_epochs is None:
        final_epochs = epochs
    if epochs < 1 or final_epochs < 1:
        raise ValueError("epochs and final_epochs must be >= 1")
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
    cache_path = f"../cache/domains_{source_hospital}_to_{target_hospital}_{ot_method}.pt"
    domains = get_domains(teacher, source_trainloader, target_trainloader, device, K=K,
                          cache_path=cache_path, ot_method=ot_method)

    source_acc_history= []
    target_acc_history = []

    n_domains = K
    for k, domain in enumerate(domains):
        domain = domain.to(device)
        # Keep ratio grows linearly across the intermediate domains
        t = k / (n_domains - 1) if n_domains > 1 else 1.0
        current_keep_ratio = keep_ratio + t * (final_keep_ratio - keep_ratio)
        current_epochs = int(round(epochs + t * (final_epochs - epochs)))
        print(f"Intermediate domain {k}: keep_ratio = {current_keep_ratio:.3f}, epochs = {current_epochs}")
        # Create a new dataset for the intermediate domain
        # Pseudo-labels always come from the (frozen) teacher
        pseudo_labels, indexes = get_labels_from_model(teacher, torch.utils.data.DataLoader(domain, batch_size=512, shuffle=False), device, current_keep_ratio, median_threshold)
        # pseudo_labels is already a tensor; domain holds encoder embeddings (N, 256)
        intermediate_dataset = torch.utils.data.TensorDataset(domain[indexes], pseudo_labels)
        intermediate_loader = torch.utils.data.DataLoader(intermediate_dataset, batch_size=512, shuffle=True)

        print(f"Training student on intermediate domain {k}/{K-1} with {len(intermediate_dataset)} samples.")

    
        # Encoder is frozen and the domains live in embedding space, so we train the student's classifier head
        optimizer = torch.optim.Adam(student.classifier.parameters(), lr=lr)
        criterion = torch.nn.BCELoss()  # classifier already ends with Sigmoid

        student.train()
        for epoch in range(current_epochs):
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

def evaluate(model, dataloader, device):
    model.eval()
    accuracies = []
    with torch.no_grad():
        for features, labels, _ in dataloader:
            features, labels = features.to(device), labels.to(device).float()
            outputs = model(features).squeeze(1)
            accuracies.append(((outputs > 0.5).float() == labels).float().mean().item())
    return np.mean(accuracies)


def adapt_directly_to_target(source_hospital, target_hospital, weights_path, lr=1e-3, epochs=10, keep_ratio=0.5, final_keep_ratio=1.0, rounds=1, median_threshold=True):
    """Baseline without intermediate domains or optimal transport.

    The source model pseudo-labels the target embeddings directly (median threshold, so
    half are labelled tumor; only the `keep_ratio` most confident are kept, class-balanced)
    and the classifier head is trained on them. With rounds > 1 the pseudo-labels are
    regenerated from the updated model each round (plain self-training on the target).
    With median_threshold=False the predictions are thresholded at 0.5 instead and a
    50/50 subset of the most confident pseudo-labels is kept (see get_labels_from_model).

    The fraction of most-confident pseudo-labels kept grows linearly from `keep_ratio`
    in the first round to `final_keep_ratio` in the last one (with rounds=1, the single
    round uses `final_keep_ratio`, as adapt_to_target does with a single domain).
    """
    if not (0 < keep_ratio <= 1 and 0 < final_keep_ratio <= 1):
        raise ValueError("keep_ratio and final_keep_ratio must be in (0, 1]")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = gda_classifier().to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    for p in model.encoder.parameters():
        p.requires_grad = False

    source_set, target_set = hospital_subset(source_hospital), hospital_subset(target_hospital)
    _, source_val_set = torch.utils.data.random_split(source_set, [int(0.8 * len(source_set)), len(source_set) - int(0.8 * len(source_set))])
    target_train_set, target_val_set = torch.utils.data.random_split(target_set, [int(0.8 * len(target_set)), len(target_set) - int(0.8 * len(target_set))])

    target_trainloader = torch.utils.data.DataLoader(target_train_set, batch_size=32, shuffle=False)
    source_valloader = torch.utils.data.DataLoader(source_val_set, batch_size=32, shuffle=False)
    target_valloader = torch.utils.data.DataLoader(target_val_set, batch_size=32, shuffle=False)

    # Encoder is frozen, so the target embeddings only need computing once
    target_embeddings = get_embeddings(model, target_trainloader, device).to(device)

    source_acc_history = [evaluate(model, source_valloader, device)]
    target_acc_history = [evaluate(model, target_valloader, device)]
    print(f"Before adaptation: source acc {source_acc_history[0]:.4f}, target acc {target_acc_history[0]:.4f}")

    criterion = torch.nn.BCELoss()  # classifier already ends with Sigmoid
    for r in range(rounds):
        # Keep ratio grows linearly across the rounds
        t = r / (rounds - 1) if rounds > 1 else 1.0
        current_keep_ratio = keep_ratio + t * (final_keep_ratio - keep_ratio)
        pseudo_labels, indexes = get_labels_from_model(model, torch.utils.data.DataLoader(target_embeddings, batch_size=512, shuffle=False), device, current_keep_ratio, median_threshold)
        loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(target_embeddings[indexes], pseudo_labels), batch_size=512, shuffle=True)
        print(f"Round {r+1}/{rounds}: keep_ratio = {current_keep_ratio:.3f}, training on {len(indexes)} pseudo-labelled target samples.")

        optimizer = torch.optim.Adam(model.classifier.parameters(), lr=lr)
        model.train()
        for epoch in range(epochs):
            for features, labels in loader:
                features, labels = features.to(device), labels.to(device).float()
                optimizer.zero_grad()
                loss = criterion(model.classifier(features).squeeze(1), labels)
                loss.backward()
                optimizer.step()

        source_acc_history.append(evaluate(model, source_valloader, device))
        target_acc_history.append(evaluate(model, target_valloader, device))
        print(f"After round {r+1}: source acc {source_acc_history[-1]:.4f}, target acc {target_acc_history[-1]:.4f}")

    torch.save(model.state_dict(), "final_model_weights_direct.pth")
    return model, source_acc_history, target_acc_history
