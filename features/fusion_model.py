import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import joblib


class FusionModel(nn.Module):
    def __init__(self, cnn_dim=256, gcs_dim=64, embed_dim=128):
        super().__init__()

        self.fusion = nn.Sequential(
            nn.Linear(cnn_dim + gcs_dim, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),

            nn.Linear(256, embed_dim)
        )

    def forward(self, cnn_feat, gcs_feat):
        x = torch.cat([cnn_feat, gcs_feat], dim=1)
        emb = self.fusion(x)
        emb = F.normalize(emb, p=2, dim=1)
        return emb

class FusionExtractor:
    def __init__(self, cnn_extractor, gcs_extractor, pca, fusion_model, device='cpu'):
        self.cnn_extractor = cnn_extractor
        self.gcs_extractor = gcs_extractor
        self.pca = pca
        self.model = fusion_model.to(device)
        self.model.eval()
        self.device = device

    def extract(self, image):
        with torch.no_grad():
            cnn_f = self.cnn_extractor.extract(image)

            gcs = self.gcs_extractor.extract(image)
            gcs = self.pca.transform([gcs])[0]

            cnn_f = torch.tensor(cnn_f, dtype=torch.float32).unsqueeze(0).to(self.device)
            gcs = torch.tensor(gcs, dtype=torch.float32).unsqueeze(0).to(self.device)

            emb = self.model(cnn_f, gcs)

            return emb.cpu().numpy().flatten()