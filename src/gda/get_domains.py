import torch
import ot

def get_embeddings(model, dataloader, device):
    model.eval()
    embeddings = []
    with torch.no_grad():
        for images,_,_ in dataloader:
            # WILDS datasets yield (x, y, metadata); Unlabeled yields x alone
            images = images.to(device)
            embedding = model.encoder(images)  # Get the embeddings from the encoder
            embeddings.append(embedding.cpu())
          
    return torch.cat(embeddings, dim=0)

def transport_in_chunks(Sd, Td, chunk_size=4096, reg=1e-2):
    T = torch.empty_like(Sd)
    perm = torch.randperm(Sd.size(0), device=Sd.device)

    for start in range(0, Sd.size(0), chunk_size):
        src_idx = perm[start:start + chunk_size]
        tgt_idx = torch.randperm(Td.size(0), device=Td.device)[:len(src_idx)]
        src, tgt = Sd[src_idx], Td[tgt_idx]

        cost = torch.cdist(src, tgt) ** 2
        cost = cost / cost.max()

        a = torch.full((len(src),), 1 / len(src), device=Sd.device)
        b = torch.full((len(tgt),), 1 / len(tgt), device=Td.device)
        P = ot.sinkhorn(a, b, cost, reg=reg, method="sinkhorn_log")

        T[src_idx] = P @ tgt / a[:, None]

    return T

import os
import torch


def get_domains(model, source_loader, target_loader, device, K=5,
                cache_path="../cache/domains_0_to_1_cache.pt", recompute=False):
    if os.path.exists(cache_path) and not recompute:
        cache = torch.load(cache_path, map_location=device)
        Sd, Td, T = cache["Sd"], cache["Td"], cache["T"]
    else:
        Sd = get_embeddings(model, source_loader, device)
        Td = get_embeddings(model, target_loader, device)
        T = transport_in_chunks(Sd, Td, reg=1e-2)

        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        torch.save({"Sd": Sd.cpu(), "Td": Td.cpu(), "T": T.cpu()}, cache_path)

    domains = [(1 - k / K) * Sd + (k / K) * T for k in range(1, K)]
    return domains
