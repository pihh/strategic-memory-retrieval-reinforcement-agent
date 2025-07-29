import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.constants import DEFAULT_DEVICE
def compute_label_from_oracle(entry, threshold=0.5):
    return int(entry.oracle_score >= threshold)

def compute_threshold_by_percentile(entries, percentile=75):
    scores = np.array([e.oracle_score for e in entries])
    return np.percentile(scores, percentile)
    
class MemoryLabeler:
    def __init__(self, threshold=0.5):
        self.threshold = threshold

    def label_entries(self, entries: list):
        for entry in entries:
            entry.label = compute_label_from_oracle(entry, self.threshold)
        return entries
        
class MemoryTripletSampler:
    def __init__(self, memory_entries):
        self.memory_entries = memory_entries
        self.positives = [e for e in memory_entries if e.label == 1]
        self.negatives = [e for e in memory_entries if e.label == 0]

    def sample_triplet(self):
        """
        Returns: anchor, positive, negative (all StrategicMemoryEntry)
        """
        anchor = random.choice(self.memory_entries)

        # Same label positives (ideally useful ones)
        if anchor.label == 1 and len(self.positives) > 1:
            pos = random.choice([e for e in self.positives if e is not anchor])
        else:
            pos = anchor  # fallback: self-positive

        # Opposite label negatives
        if anchor.label == 1:
            if self.negatives:
                neg = random.choice(self.negatives)
            else:
                neg = anchor  # fallback
        else:
            if self.positives:
                neg = random.choice(self.positives)
            else:
                neg = anchor  # fallback

        return anchor, pos, neg

    def sample_batch(self, batch_size=32):
        triplets = [self.sample_triplet() for _ in range(batch_size)]
        return triplets

class ProjectionHead(nn.Module):
    def __init__(self, input_dim, hidden_dim=128):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

    def forward(self, x):
        return F.normalize(self.proj(x), dim=-1)
        

def triplet_loss(anchor, positive, negative, margin=0.2, distance='cosine'):
    """
    anchor, positive, negative: [B, D] tensors
    """
    if distance == 'cosine':
        anchor = F.normalize(anchor, dim=-1)
        positive = F.normalize(positive, dim=-1)
        negative = F.normalize(negative, dim=-1)

        pos_sim = F.cosine_similarity(anchor, positive)
        neg_sim = F.cosine_similarity(anchor, negative)
        loss = F.relu(margin - pos_sim + neg_sim)  # we want pos_sim > neg_sim
    else:
        # Euclidean distance
        pos_dist = F.pairwise_distance(anchor, positive)
        neg_dist = F.pairwise_distance(anchor, negative)
        loss = F.relu(pos_dist - neg_dist + margin)

    return loss.mean()


import torch
import torch.optim as optim
from tqdm import trange

def pretrain_encoder_contrastive(encoder, memory_buffer, epochs=10, batch_size=64, lr=1e-4, device=DEFAULT_DEVICE):
    encoder = encoder.to(device)
    encoder.train()

    sampler = MemoryTripletSampler(memory_buffer.memories)
    optimizer = optim.Adam(encoder.parameters(), lr=lr)

    for epoch in range(epochs):
        total_loss = 0.0

        for _ in trange(len(memory_buffer.memories) // batch_size, desc=f"Epoch {epoch+1}"):
            triplets = sampler.sample_batch(batch_size=batch_size)

            anchors  = torch.tensor(np.stack([t[0].features for t in triplets]), dtype=torch.float32).to(device)
            positives = torch.tensor(np.stack([t[1].features for t in triplets]), dtype=torch.float32).to(device)
            negatives = torch.tensor(np.stack([t[2].features for t in triplets]), dtype=torch.float32).to(device)

            anchor_emb = encoder(anchors)
            pos_emb = encoder(positives)
            neg_emb = encoder(negatives)

            loss = triplet_loss(anchor_emb, pos_emb, neg_emb)
            total_loss += loss.item()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        avg_loss = total_loss / (len(memory_buffer.memories) // batch_size)
        print(f"Epoch {epoch+1} | Loss: {avg_loss:.4f}")

    return encoder
