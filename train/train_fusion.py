import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split

from utils import get_dataset
from features.cnn import CNNModel, CNNFeatureExtractor
from features.novel import GCSFeatureExtractor
from features.fusion_model import FusionModel

from sklearn.decomposition import PCA
import numpy as np
import joblib

MODEL_DIR = "models"

def ensure_model_dir():
    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR)

def get_dataset_config(dataset_name):
    dataset_name = dataset_name.lower()

    if dataset_name == "mnist":
        return {"inchannels": 1}
    elif dataset_name == "cifar10":
        return {"inchannels": 3}
    elif dataset_name == "stl10":
        return {"inchannels": 3}
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")
# ============================================================
# Triplet Dataset
# ============================================================

class TripletDataset(torch.utils.data.Dataset):
    def __init__(self, dataset):
        self.dataset = dataset

        # Extract labels once → shape: (N,)
        self.labels = np.array([dataset[i][1] for i in range(len(dataset))])

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        # anchor: (C, H, W)
        anchor, label = self.dataset[idx]

        # Sample positive and negative indices
        pos_idx = np.random.choice(np.where(self.labels == label)[0])
        neg_idx = np.random.choice(np.where(self.labels != label)[0])

        # positive, negative: (C, H, W)
        positive = self.dataset[pos_idx][0]
        negative = self.dataset[neg_idx][0]

        return anchor, positive, negative


# ============================================================
# PCA for GCS
# ============================================================

def fit_pca(dataset, gcs_extractor, dim=64):
    feats = []

    for i in range(len(dataset)):
        img, _ = dataset[i]

        # Expected: 1D feature vector
        feat = gcs_extractor.extract(img)

        # DEBUG
        if i == 0:
            print(f"[PCA DEBUG] GCS feature shape (single): {np.array(feat).shape}")

        feats.append(feat)

    feats = np.array(feats)  # Shape: (N, F)

    print(f"[PCA DEBUG] All features shape: {feats.shape}")

    pca = PCA(n_components=dim)
    pca.fit(feats)

    return pca


# ============================================================
# Accuracy Proxy (Triplet)
# ============================================================

def triplet_accuracy(a, p, n):
    # a, p, n: (B, D)

    d_ap = torch.norm(a - p, dim=1)  # (B,)
    d_an = torch.norm(a - n, dim=1)  # (B,)

    correct = (d_ap < d_an).float().mean()

    return correct.item()


# ============================================================
# Training
# ============================================================

def train(dataset_name="cifar10", batch_size=128, epochs=50):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"[INFO] Using device: {device}")
    print(f"[INFO] Dataset: {dataset_name}")

    full_dataset, _ = get_dataset(dataset_name, split='train')

    train_size = int(0.9 * len(full_dataset))
    val_size = len(full_dataset) - train_size

    train_subset, val_subset = random_split(full_dataset, [train_size, val_size])

    train_data = TripletDataset(train_subset)
    val_data = TripletDataset(val_subset)

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)

    # ---------------- Config ----------------
    config = get_dataset_config(dataset_name)
    inchannels = config["inchannels"]


    # ---- CNN (frozen) ----
     # ---------------- CNN (frozen) ----------------
    cnn_model = CNNModel(inchannels=inchannels, embed_dim=256)

    cnn_path = os.path.join(MODEL_DIR, f"best_cnn_{dataset_name}.pth")

    if not os.path.exists(cnn_path):
        raise ValueError(f"❌ CNN model not found: {cnn_path}")
    cnn_model.load_state_dict(torch.load(cnn_path, map_location=device))
    cnn_model.eval()

    cnn_extractor = CNNFeatureExtractor(cnn_model, device)

    # ---- GCS ----
    gcs_extractor = GCSFeatureExtractor()
    pca_path = os.path.join(MODEL_DIR, f"pca_{dataset_name}.pkl")
    if os.path.exists(pca_path):
        print("[INFO] Loading existing PCA...")
        pca = joblib.load(pca_path)
    else:
        print("[INFO] Fitting new PCA...")
        pca = fit_pca(train_subset, gcs_extractor, dim=64)

        ensure_model_dir()
        joblib.dump(pca, pca_path)
        print(f"[INFO] PCA saved at {pca_path}")

    # ---- Fusion Model ----
    model = FusionModel().to(device)

    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.TripletMarginLoss(margin=1.0)

    # ---- Early stopping ----
    best_val_loss = float('inf')
    patience = 5
    patience_counter = 0

    # ============================================================
    # Helper for GCS batch
    # ============================================================
    def gcs_batch(x):
        feats = []

        # x: (B, C, H, W)
        for img in x:
            img_cpu = img.detach().cpu()

            feat = gcs_extractor.extract(img_cpu)
            feats.append(feat)

        feats = np.array(feats)  # (B, F_raw)

        # DEBUG
        # print(f"[GCS DEBUG] Before PCA shape: {feats.shape}")

        feats = pca.transform(feats)  # (B, 64)

        # print(f"[GCS DEBUG] After PCA shape: {feats.shape}")

        return torch.tensor(feats, dtype=torch.float32, device=device)


    # ============================================================
    # Training Loop
    # ============================================================

    for epoch in range(epochs):

        # ---------------- TRAIN ----------------
        model.train()
        train_loss, train_acc = 0, 0

        for batch_idx, (anchor, pos, neg) in enumerate(train_loader):

            # anchor/pos/neg: (B, C, H, W)
            anchor, pos, neg = anchor.to(device), pos.to(device), neg.to(device)

            # print(f"\n[TRAIN DEBUG] Batch {batch_idx}")
            print(f"Anchor shape: {anchor.shape}")

            # ---------------- CNN FEATURES ----------------
            with torch.no_grad():
                a_cnn = torch.tensor(cnn_extractor.extractBatch(anchor), device=device)
                p_cnn = torch.tensor(cnn_extractor.extractBatch(pos), device=device)
                n_cnn = torch.tensor(cnn_extractor.extractBatch(neg), device=device)

            # Expected: (B, 256)
            # print(f"a_cnn shape: {a_cnn.shape}")

            # SAFETY CHECK
            assert len(a_cnn.shape) == 2, "CNN output must be (B, D)"

            # ---------------- GCS FEATURES ----------------
            a_gcs = gcs_batch(anchor)
            p_gcs = gcs_batch(pos)
            n_gcs = gcs_batch(neg)

            # Expected: (B, 64)
            # print(f"a_gcs shape: {a_gcs.shape}")

            # SAFETY CHECK
            assert len(a_gcs.shape) == 2, "GCS output must be (B, D)"

            # ---------------- FUSION ----------------
            a_emb = model(a_cnn, a_gcs)
            p_emb = model(p_cnn, p_gcs)
            n_emb = model(n_cnn, n_gcs)

            # Expected: (B, D_fused)
            print(f"a_emb shape: {a_emb.shape}")

            # SAFETY CHECK
            assert a_emb.shape == p_emb.shape == n_emb.shape, "Embedding mismatch"

            # ---------------- LOSS ----------------
            loss = criterion(a_emb, p_emb, n_emb)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            train_acc += triplet_accuracy(a_emb, p_emb, n_emb)


        train_loss /= len(train_loader)
        train_acc /= len(train_loader)

        # ---------------- VALIDATION ----------------
        model.eval()
        val_loss, val_acc = 0, 0

        with torch.no_grad():
            for anchor, pos, neg in val_loader:

                anchor, pos, neg = anchor.to(device), pos.to(device), neg.to(device)

                a_cnn = torch.tensor(cnn_extractor.extractBatch(anchor), device=device)
                p_cnn = torch.tensor(cnn_extractor.extractBatch(pos), device=device)
                n_cnn = torch.tensor(cnn_extractor.extractBatch(neg), device=device)

                a_gcs = gcs_batch(anchor)
                p_gcs = gcs_batch(pos)
                n_gcs = gcs_batch(neg)

                a_emb = model(a_cnn, a_gcs)
                p_emb = model(p_cnn, p_gcs)
                n_emb = model(n_cnn, n_gcs)

                loss = criterion(a_emb, p_emb, n_emb)

                val_loss += loss.item()
                val_acc += triplet_accuracy(a_emb, p_emb, n_emb)

        val_loss /= len(val_loader)
        val_acc /= len(val_loader)

        print(f"\nEpoch {epoch+1} | "
              f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}")

        # ---------------- EARLY STOPPING ----------------
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            ensure_model_dir()

            fusion_path = os.path.join(MODEL_DIR, f"fusion_{dataset_name}.pth")
            torch.save(model.state_dict(), fusion_path)

            print(f"[INFO] Fusion model saved at {fusion_path}")
        else:
            patience_counter += 1

        if patience_counter >= patience:
            print("Early stopping triggered")
            break


if __name__ == "__main__":
    train()