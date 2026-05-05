# nn_dnn.py

import torch
import torch.nn as nn
import torch.nn.functional as F

class SimpleNN(nn.Module):
    def __init__(self, input_dim=3072, hidden_dim=512, embed_dim=256, num_classes=10):
        super().__init__()

        self.hidden = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU()
        )

        self.embedding = nn.Linear(hidden_dim, embed_dim)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        h = self.hidden(x)

        features = self.embedding(h)
        logits = self.classifier(h)

        return logits, features

class DeepNN(nn.Module):
    def __init__(self, input_dim=3072, embed_dim=256, num_classes=10):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Flatten(),

            nn.Linear(input_dim, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.2)
        )

        self.embedding = nn.Linear(512, embed_dim)
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        h = self.encoder(x)

        features = self.embedding(h)
        logits = self.classifier(h)

        return logits, features

class NNFeatureExtractor:
    def __init__(self, model, device='cpu'):
        self.model = model.to(device)
        self.model.eval()
        self.device = device

    def extract(self, image):
        """
        image: single image tensor (C, H, W)
        """
        with torch.no_grad():

            if image.dim() == 3:
                image = image.unsqueeze(0)

            image = image.to(self.device)

            _, features = self.model(image)

            features = F.normalize(features, p=2, dim=1)

            return features.cpu().numpy().flatten()