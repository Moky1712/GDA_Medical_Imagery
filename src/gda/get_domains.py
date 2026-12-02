from gda.data import hospital_subset, Unlabeled
from gda.models import gda_classifier
import torch
import ot
from gda.data import hospital_subset, Unlabeled

def get_embeddings(model, dataloader, device):
    model.eval()
    embeddings = []
    with torch.no_grad():
        for images, label in dataloader:
            images = images.to(device)
            embedding = model.encoder(images)  # Get the embeddings from the encoder
            embeddings.append(embedding.cpu())
          
    return torch.cat(embeddings, dim=0)

def get_domains(model, source_loader, target_loader, device, K=5):
    Sd= get_embeddings(model, source_loader, device)
    Td = get_embeddings(model, target_loader, device)

    # Compute the cost matrix
    cost_matrix = ot.dist(Sd, Td, metric='euclidean')
    # Compute the optimal transport plan using Sinkhorn algorithm
    source_weights = torch.ones(Sd.size(0)) / Sd.size(0)
    target_weights = torch.ones(Td.size(0)) / Td.size(0)

    transport_plan = ot.sinkhorn(source_weights.numpy(), target_weights.numpy(), cost_matrix.numpy(), reg=1e-3)

    domains = [(1 - k/K) * Sd + (k/K) * Td for k in range(1, K)]
    return domains, transport_plan

