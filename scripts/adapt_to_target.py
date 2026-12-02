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
        for i, (images, _, _) in enumerate(dataloader):
            images = images.to(device)
            outputs = model.encoder(images)  # Use the encoder part of the model
            for j, output in enumerate(outputs):
                if output > confidence_threshold:
                    pseudo_labels.append(1.0)
                    indexes.append(i * dataloader.batch_size + j)
                elif output < (1 - confidence_threshold):
                    pseudo_labels.append(0.0)
                    indexes.append(i * dataloader.batch_size + j)
    return torch.tensor(pseudo_labels), torch.tensor(indexes)

def adapt_to_target(source_hospital, target_hospital, K=5, epochs=5, confidence_threshold=0.9):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = gda_classifier().to(device)
    model.load_state_dict(torch.load("model_weights.pth", map_location=device, weights_only=True))
    for p in model.encoder.parameters():
        p.requires_grad = False

    source_train_set, source_val_set = torch.utils.data.random_split(hospital_subset(source_hospital), [int(0.8 * len(hospital_subset(source_hospital))), len(hospital_subset(source_hospital)) - int(0.8 * len(hospital_subset(source_hospital)))])
    target_train_set, target_val_set = torch.utils.data.random_split(hospital_subset(target_hospital), [int(0.8 * len(hospital_subset(target_hospital))), len(hospital_subset(target_hospital)) - int(0.8 * len(hospital_subset(target_hospital)))])

    source_trainloader = torch.utils.data.DataLoader(source_train_set, batch_size=32, shuffle=False)
    target_trainloader = torch.utils.data.DataLoader(target_train_set, batch_size=32, shuffle=False)

    source_valloader = torch.utils.data.DataLoader(source_val_set, batch_size=32, shuffle=False)
    target_valloader = torch.utils.data.DataLoader(target_val_set, batch_size=32, shuffle=False)
    domains, transport_plan = get_domains(model, source_trainloader, target_trainloader, device, K=5)

    source_accuracies = []
    target_accuracies = []
    for k, domain in enumerate(domains):
        # Create a new dataset for the intermediate domain
        pseudo_labels, indexes = get_labels_from_model(model, torch.utils.data.DataLoader(domain, batch_size=512, shuffle=False), device, confidence_threshold)

        dataset = torch.utils.data.TensorDataset(domain[indexes], torch.stack(pseudo_labels))
        intermediate_dataset = torch.utils.data.TensorDataset(dataset, torch.zeros(domain.size(0)))
        intermediate_loader = torch.utils.data.DataLoader(intermediate_dataset, batch_size=32, shuffle=True)

        print(f"Training on intermediate domain {k+1}/{K-1} with {len(intermediate_dataset)} samples.")
        
        optimizer = torch.optim.Adam(model.encoder.parameters(), lr=1e-4)
        criterion = torch.nn.BCEWithLogitsLoss()

        model.train()
        for epoch in range(epochs):  
            for features, labels in intermediate_loader:
                features, labels = features.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = model.encoder(features)  # Use the encoder part of the model
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

        model.eval()
        for features, labels in target_valloader:
            features, labels = features.to(device), labels.to(device)
            outputs = model.encoder(features)
            loss = criterion(outputs, labels)
            accuracy = ((outputs > 0.5) == labels).float().mean()
            target_accuracies.append(accuracy.item())
        print(f"Validation Loss on target domain after training on intermediate domain {k+1}: {loss.item()}")
        print(f"Validation Accuracy on target domain after training on intermediate domain {k+1}: {np.mean(target_accuracies):.4f}")

        for features, labels in source_valloader:
            features, labels = features.to(device), labels.to(device)
            outputs = model.encoder(features)
            loss = criterion(outputs, labels)
            accuracy = ((outputs > 0.5) == labels).float().mean()
            source_accuracies.append(accuracy.item())
        print(f"Validation Loss on source domain after training on intermediate domain {k+1}: {loss.item()}")
        print(f"Validation Accuracy on source domain after training on intermediate domain {k+1}: {np.mean(source_accuracies):.4f}")
        torch.save(model.state_dict(), f"model_weights_after_intermediate_{k+1}.pth")

    torch.save(model.state_dict(), f"final_model_weights.pth")
    return model,source_accuracies, target_accuracies