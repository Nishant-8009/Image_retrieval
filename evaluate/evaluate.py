import argparse
import os
import numpy as np
import torch
import joblib

from  utils import get_dataset
from retrieval import ImageRetrievalSystem

# Feature extractors
from features.lbp import LBPFeatureExtractor
from features.novel import GCSFeatureExtractor
from features.cnn import CNNModel, CNNFeatureExtractor
from features.neural import SimpleNN, DeepNN, NNFeatureExtractor
from features.fusion_model import FusionModel, FusionExtractor
from features.inter_intra_color_with_lbp_cnn import ColorFeatureExtractor, ColorLBPExtractor, ColorCNNExtractor

# Optional methods
from comparison.CoLLAGe import CoLLAGeFeatureExtractor
from comparison.CoHOG import CoHOGFeatureExtractor


MODEL_DIR = "models"


# ============================================================
# Dataset Config
# ============================================================
def get_dataset_config(dataset_name):
    if dataset_name == "mnist":
        return {"inchannels": 1, "input_dim": 784}
    elif dataset_name == "cifar10":
        return {"inchannels": 3, "input_dim": 3 * 32 * 32}
    elif dataset_name == "stl10":
        return {"inchannels": 3, "input_dim": 3 * 96 * 96}
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")


# ============================================================
# Metrics
# ============================================================
def compute_metrics(rs, extractor, dataset, K=5):

    precision_list, recall_list, ap_list, mrr_list = [], [], [], []
    db_labels = np.array(rs.labels)

    for i in range(len(dataset)):

        img, label = dataset[i]
        indices, _ = rs.retrieve(img, extractor, top_k=K)

        retrieved_labels = db_labels[indices]
        rel = (retrieved_labels == label).astype(int)

        precision_list.append(rel.sum() / K)

        total_rel = np.sum(db_labels == label)
        recall_list.append(rel.sum() / total_rel)

        # AP
        cum_rel, ap = 0, 0
        for j in range(K):
            if rel[j]:
                cum_rel += 1
                ap += cum_rel / (j + 1)
        ap_list.append(ap / total_rel)

        # MRR
        ranks = np.where(rel == 1)[0]
        mrr_list.append(1 / (ranks[0] + 1) if len(ranks) > 0 else 0)

    return {
        "Precision@K": np.mean(precision_list),
        "Recall@K": np.mean(recall_list),
        "mAP": np.mean(ap_list),
        "MRR": np.mean(mrr_list)
    }


# ============================================================
# Build Extractor
# ============================================================
def build_extractor(method, dataset_name, device):

    config = get_dataset_config(dataset_name)
    inchannels = config["inchannels"]
    input_dim = config["input_dim"]

    method = method.lower()

    # ---------------- LBP ----------------
    if method == "lbp":
        return LBPFeatureExtractor(), "cosine"

    # ---------------- GCS ----------------
    if method == "novel":
        return GCSFeatureExtractor(), "cosine"

    # ---------------- NN ----------------
    if method == "nn":
        model = SimpleNN(input_dim=input_dim)
        path = os.path.join(MODEL_DIR, f"best_nn_{dataset_name}.pth")
        model.load_state_dict(torch.load(path, map_location=device))
        return NNFeatureExtractor(model, device), "cosine"

    # ---------------- DNN ----------------
    if method == "dnn":
        model = DeepNN(input_dim=input_dim)
        path = os.path.join(MODEL_DIR, f"best_dnn_{dataset_name}.pth")
        model.load_state_dict(torch.load(path, map_location=device))
        return NNFeatureExtractor(model, device), "cosine"

    # ---------------- CNN ----------------
    if method == "cnn":
        model = CNNModel(inchannels=inchannels, embed_dim=256)
        path = os.path.join(MODEL_DIR, f"best_cnn_{dataset_name}.pth")
        model.load_state_dict(torch.load(path, map_location=device))
        return CNNFeatureExtractor(model, device), "cosine"

    # ---------------- Fusion ----------------
    if method == "fusion":

        # CNN
        cnn_model = CNNModel(inchannels=inchannels, embed_dim=256)
        cnn_model.load_state_dict(
            torch.load(os.path.join(MODEL_DIR, f"best_cnn_{dataset_name}.pth"), map_location=device)
        )
        cnn_model.eval()
        cnn_ext = CNNFeatureExtractor(cnn_model, device)

        # GCS
        gcs_ext = GCSFeatureExtractor()

        # PCA
        pca_path = os.path.join(MODEL_DIR, f"pca_{dataset_name}.pkl")
        pca = joblib.load(pca_path)

        # Fusion model
        fusion_model = FusionModel().to(device)
        fusion_model.load_state_dict(
            torch.load(os.path.join(MODEL_DIR, f"fusion_{dataset_name}.pth"), map_location=device)
        )
        fusion_model.eval()

        extractor = FusionExtractor(cnn_ext, gcs_ext, pca, fusion_model, device)
        return extractor, "cosine"

    # ---------------- CoLLAGe ----------------
    if method == "collage":
        return CoLLAGeFeatureExtractor(), "cosine"

    # ---------------- CoHOG ----------------
    if method == "cohog":
        return CoHOGFeatureExtractor(), "cosine"
    
    # ---------------- COLOR ----------------
    if method == "color":
        return ColorFeatureExtractor(), "cosine"
    if method == "color+lbp":
        return ColorLBPExtractor(), "cosine"
    if method == "color+cnn":
        # Load CNN for Color+CNN
        cnn_model = CNNModel(inchannels=config["inchannels"], embed_dim=256)
        cnn_model.load_state_dict(torch.load(os.path.join(MODEL_DIR,f"best_cnn_{dataset_name}.pth"), map_location=device))
        cnn_model.eval()
        cnn_ext = CNNFeatureExtractor(cnn_model, device)
        return ColorCNNExtractor(cnn_ext), "cosine"
    
    raise ValueError(f"Unknown method: {method}")


# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--dataset", type=str, default="cifar10",
                        help="mnist | cifar10 | stl10")

    parser.add_argument("--method", type=str, default="cnn",
                        help="cnn | nn | dnn | lbp | gcs | fusion | collage | cohog | color | color+lbp | color+cnn")

    parser.add_argument("--k", type=int, default=5)

    args = parser.parse_args()

    dataset_name = args.dataset.lower()
    method = args.method.lower()
    K = args.k

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    print(f"[INFO] Dataset: {dataset_name}")
    print(f"[INFO] Method: {method}")
    print(f"[INFO] Device: {device}")

    # ---------------- Dataset ----------------
    train_dataset, _ = get_dataset(dataset_name, split='train')
    test_dataset, _ = get_dataset(dataset_name, split='test')

    # ---------------- Extractor ----------------
    extractor, metric = build_extractor(method, dataset_name, device)

    # ---------------- Retrieval ----------------
    rs = ImageRetrievalSystem(metric=metric)

    print("[INFO] Building database...")
    rs.build_database(train_dataset, extractor)

    print("[INFO] Evaluating...")
    results = compute_metrics(rs, extractor, test_dataset, K)

    print("\n===== FINAL RESULTS =====")
    for k, v in results.items():
        print(f"{k}: {v:.4f}")