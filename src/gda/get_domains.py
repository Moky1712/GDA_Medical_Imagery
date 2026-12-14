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

def transport_in_chunks(Sd, Td, chunk_size=8192, reg=1e-5, method="emd"):
    """OT map Sd -> Td, solved on random chunks so the cost matrix fits in memory.
    method="sinkhorn" (entropic) or "emd" (exact; keep chunk_size <= ~4096, it is O(n^3))."""
    T = torch.empty_like(Sd)
    perm = torch.randperm(Sd.size(0), device=Sd.device)

    for start in range(0, Sd.size(0) , chunk_size):
        src_idx = perm[start:start + chunk_size]
        tgt_idx = torch.randperm(Td.size(0), device=Td.device)[:len(src_idx)]
        src, tgt = Sd[src_idx], Td[tgt_idx]

        cost = torch.cdist(src, tgt) ** 2
        cost = cost / cost.max()

        a = torch.full((len(src),), 1 / len(src), device=Sd.device)
        b = torch.full((len(tgt),), 1 / len(tgt), device=Td.device)
        if method == "emd":
            P = ot.emd(a, b, cost, numItermax=1_000_000)
        else:
            P = ot.sinkhorn(a, b, cost, reg=reg, method="sinkhorn_log")

        T[src_idx] = P @ tgt / a[:, None]

    return T

import os
import torch


def get_domains(model, source_loader, target_loader, device, K=100,
                cache_path=None, recompute=False, ot_method="emd"):
   
    if cache_path is not None and os.path.exists(cache_path) and not recompute:
        cache = torch.load(cache_path, map_location="cpu")
        Sd, Td, T = cache["Sd"], cache["Td"], cache["T"]
    else:
        Sd = get_embeddings(model, source_loader, device)
        Td = get_embeddings(model, target_loader, device)
       

        # Never build the full |Sd| x |Td| cost matrix (~47k x 28k): it exhausts RAM
        # and crashes the kernel. Exact EMD is done per chunk instead.
        if ot_method == "emd":
            T = transport_in_chunks(Sd, Td, method="emd")
        else:
            T = transport_in_chunks(Sd, Td, reg=1e-4)
        if cache_path is not None:
            os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
            torch.save({"Sd": Sd.cpu(), "Td": Td.cpu(), "T": T.cpu()}, cache_path)

    # Generator: materialising all K-1 domains at once costs ~K * |Sd| * 256 * 4 bytes (~5 GB for K=100)
    return ((1 - k / K) * Sd + (k / K) * T for k in range(1, K+1))
