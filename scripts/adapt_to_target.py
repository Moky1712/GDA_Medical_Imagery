from gda.get_domains import get_domains
from gda.data import hospital_subset, Unlabeled
from gda.models import gda_classifier
import torch
import numpy as np

def get_labels_from_model(model, dataloader, device, confidence_threshold=0.9):
    model.eval()
    pseudo_labels = []
    indexes = []
    with torch.no_grad():
        for i, embeddings in enumerate(dataloader):
            outputs = model.classifier(embeddings.to(device))  
            for j, output in enumerate(outputs):
                if output > confidence_threshold:
                    pseudo_labels.append(1.0)
                    indexes.append(i * dataloader.batch_size + j)
                elif output < (1 - confidence_threshold):
                    pseudo_labels.append(0.0)
                    indexes.append(i * dataloader.batch_size + j)
    
    return torch.tensor(pseudo_labels, device=device), torch.tensor(indexes, device=device)

def adapt_to_target(source_hospital, target_hospital,weights_path,lr=1e-3, K=100, epochs=10, confidence_threshold=0.9,ot_method="emd"):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = gda_classifier().to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    for p in model.encoder.parameters():
        p.requires_grad = False

    source_train_set, source_val_set = torch.utils.data.random_split(hospital_subset(source_hospital), [int(0.8 * len(hospital_subset(source_hospital))), len(hospital_subset(source_hospital)) - int(0.8 * len(hospital_subset(source_hospital)))])
    target_train_set, target_val_set = torch.utils.data.random_split(hospital_subset(target_hospital), [int(0.8 * len(hospital_subset(target_hospital))), len(hospital_subset(target_hospital)) - int(0.8 * len(hospital_subset(target_hospital)))])

    source_trainloader = torch.utils.data.DataLoader(source_train_set, batch_size=32, shuffle=False)
    target_trainloader = torch.utils.data.DataLoader(target_train_set, batch_size=32, shuffle=False)

    source_valloader = torch.utils.data.DataLoader(source_val_set, batch_size=32, shuffle=False)
    target_valloader = torch.utils.data.DataLoader(target_val_set, batch_size=32, shuffle=False)
    domains = get_domains(model, source_trainloader, target_trainloader, device, K=K, ot_method=ot_method)

    source_acc_history= []
    target_acc_history = []

    for k, domain in enumerate(domains):
        domain = domain.to(device)
        cache_path=f"../cache/domains_{source_hospital}_to_{target_hospital}.pt"
        # Create a new dataset for the intermediate domain
        pseudo_labels, indexes = get_labels_from_model(model, torch.utils.data.DataLoader(domain, batch_size=512, shuffle=False), device, confidence_threshold)
        # pseudo_labels is already a tensor; domain holds encoder embeddings (N, 256)
        intermediate_dataset = torch.utils.data.TensorDataset(domain[indexes], pseudo_labels)
        intermediate_loader = torch.utils.data.DataLoader(intermediate_dataset, batch_size=512, shuffle=True)

        print(f"Training on intermediate domain {k}/{K-1} with {len(intermediate_dataset)} samples.")

    
        # Encoder is frozen and the domains live in embedding space, so we train the classifier head
        optimizer = torch.optim.Adam(model.classifier.parameters(), lr=lr)
        criterion = torch.nn.BCELoss()  # classifier already ends with Sigmoid

        model.train()
        for epoch in range(epochs):
            for features, labels in intermediate_loader:
                features, labels = features.to(device), labels.to(device).float()
                optimizer.zero_grad()
                outputs = model.classifier(features).squeeze(1)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

        model.eval()
        with torch.no_grad():
            accuracies = []
            for features, labels, _ in target_valloader:
                features, labels = features.to(device), labels.to(device).float()
                outputs = model(features).squeeze(1)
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
                outputs = model(features).squeeze(1)
                loss = criterion(outputs, labels)
                accuracy = ((outputs > 0.5).float() == labels).float().mean()
                accuracies.append(accuracy.item())
            source_acc_history.append(np.mean(accuracies))
        print(f"Validation Loss on source domain after training on intermediate domain {k+1}: {loss.item()}")
        print(f"Validation Accuracy on source domain after training on intermediate domain {k+1}: {np.mean(accuracies):.4f}")
        torch.save(model.state_dict(), f"model_weights_after_intermediate_{k+1}.pth")

    torch.save(model.state_dict(), f"final_model_weights.pth")
    return model,source_acc_history, target_acc_history