# dashboard.py
import os
import gradio as gr
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from PIL import Image
import torchvision.transforms as T
import joblib

from utils import get_dataset
from retrieval import ImageRetrievalSystem
from features.lbp import LBPFeatureExtractor
from features.cnn import CNNModel, CNNFeatureExtractor
from features.neural import SimpleNN, DeepNN, NNFeatureExtractor
from features.novel import GCSFeatureExtractor
from features.inter_intra_color_with_lbp_cnn import ColorFeatureExtractor, ColorLBPExtractor, ColorCNNExtractor
from features.fusion_model import FusionModel, FusionExtractor

# ============================================================
# Model path registry  {(method, dataset): path}
# ============================================================
MODEL_PATHS = {
    ("nn",  "cifar10"): "models/best_nn_cifar10.pth",
    ("nn",  "stl10"):   "models/best_nn_stl10.pth",
    ("nn",  "mnist"):   "models/best_nn_mnist.pth",
    ("dnn", "cifar10"): "models/best_dnn_cifar10.pth",
    ("dnn", "stl10"):   "models/best_dnn_stl10.pth",
    ("dnn", "mnist"):   "models/best_dnn_mnist.pth",
    ("cnn", "cifar10"): "models/best_cnn_cifar10.pth",
    ("cnn", "stl10"):   "models/best_cnn_stl10.pth",
    ("cnn", "mnist"):   "models/best_cnn_mnist.pth"
}

CIFAR10_CLASSES  = ["airplane","automobile","bird","cat","deer",
                    "dog","frog","horse","ship","truck"]
STL10_CLASSES    = ["airplane","bird","car","cat","deer",
                    "dog","horse","monkey","ship","truck"]
MNIST_CLASSES    = [str(i) for i in range(10)]

DATASET_CLASSES  = {
    "cifar10": CIFAR10_CLASSES,
    "stl10":   STL10_CLASSES,
    "mnist":   MNIST_CLASSES,
}

device = "cuda" if torch.cuda.is_available() else "cpu"

# ============================================================
# Global cache  (rebuilt when dataset or method changes)
# ============================================================
_cache = {}   # keys: 'dataset', 'method', 'rs', 'extractor', 'test_ds'


def _l2(v):
    return v / (np.linalg.norm(v) + 1e-6)


# ============================================================
# Build extractor
# ============================================================
def build_extractor(method, dataset_name, pca=None):
    method = method.lower().replace(" ", "_")

    if method == "lbp":
        return LBPFeatureExtractor()

    if method == "nn":
        path = MODEL_PATHS.get(("nn", dataset_name))
        input_dim = 1 * 28 * 28 if dataset_name == "mnist" else 3 * 32 * 32
        if dataset_name == "stl10":
            input_dim = 3 * 96 * 96
        model = SimpleNN(input_dim=input_dim)
        model.load_state_dict(torch.load(path, map_location=device))
        return NNFeatureExtractor(model, device)

    if method == "dnn":
        path = MODEL_PATHS.get(("dnn", dataset_name))
        input_dim = 1 * 28 * 28 if dataset_name == "mnist" else 3 * 32 * 32
        if dataset_name == "stl10":
            input_dim = 3 * 96 * 96
        model = DeepNN(input_dim=input_dim)
        model.load_state_dict(torch.load(path, map_location=device))
        return NNFeatureExtractor(model, device)

    if method == "cnn":
        path = MODEL_PATHS.get(("cnn", dataset_name))
        if dataset_name=="mnist":
            channels=1
        else :
            channels =3
        model = CNNModel(inchannels=channels, embed_dim=256)
        model.load_state_dict(torch.load(path, map_location=device))
        return CNNFeatureExtractor(model, device)
    
    if method == "novel_(gcs)":
        return GCSFeatureExtractor(mag_bins=8, ori_bins=8)

    if method == "fusion":

        # ---------------- CNN ----------------
        path = MODEL_PATHS.get(("cnn", dataset_name))

        channels = 1 if dataset_name == "mnist" else 3

        cnn_model = CNNModel(inchannels=channels, embed_dim=256)
        cnn_model.load_state_dict(torch.load(path, map_location=device))
        cnn_model.eval()

        cnn_ext = CNNFeatureExtractor(cnn_model, device)

        # ---------------- GCS ----------------
        gcs_ext = GCSFeatureExtractor(mag_bins=8, ori_bins=8)

        # ---------------- PCA ----------------
        if pca is None:
            if not os.path.exists(f"models/pca_{dataset_name}.pkl"):
                raise ValueError("❌ PCA file not found. Train fusion model first.")
            pca = joblib.load(f"models/pca_{dataset_name}.pkl")

        # ---------------- Fusion Model ----------------
        fusion_model = FusionModel().to(device)
        fusion_model.load_state_dict(torch.load(f"models/fusion_{dataset_name}.pth", map_location=device))
        fusion_model.eval()

        # ---------------- USE CLEAN EXTRACTOR ----------------
        fusion_extractor = FusionExtractor(
            cnn_ext,
            gcs_ext,
            pca,
            fusion_model,
            device
        )

        return fusion_extractor
    
    if method == "color_only":
        return ColorFeatureExtractor()

    if method == "color_+_lbp":
        return ColorLBPExtractor()

    if method == "color_+_cnn":
        path = MODEL_PATHS.get(("cnn", dataset_name))
        if dataset_name=="mnist":
            channels=1
        else :
            channels =3
        cnn_model = CNNModel(inchannels=channels ,embed_dim=256)
        cnn_model.load_state_dict(torch.load(path, map_location=device))
        cnn_ext = CNNFeatureExtractor(cnn_model, device)
        return ColorCNNExtractor(cnn_ext)

    raise ValueError(f"Unknown method: {method}")


# ============================================================
# tensor → PIL
# ============================================================
def tensor_to_pil(t):
    if hasattr(t, "numpy"):
        arr = t.numpy()
    else:
        arr = np.array(t)
    if arr.ndim == 3 and arr.shape[0] in (1, 3):
        arr = arr.transpose(1, 2, 0)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    arr = (np.clip(arr, 0, 1) * 255).astype(np.uint8)
    return Image.fromarray(arr).resize((64, 64), Image.NEAREST)


# ============================================================
# Build / retrieve cache
# ============================================================
def ensure_cache(dataset_name, method):
    key = (dataset_name, method)
    if _cache.get("key") == key:
        return _cache["rs"], _cache["extractor"], _cache["test_ds"]

    print(f"[cache miss] Building DB: dataset={dataset_name}  method={method}")
    train_ds, _ = get_dataset(dataset_name, split="train")
    test_ds,  _ = get_dataset(dataset_name, split="test")

    extractor = build_extractor(method, dataset_name)

    rs = ImageRetrievalSystem(metric="cosine")
    rs.build_database(train_ds, extractor)

    _cache["key"]       = key
    _cache["rs"]        = rs
    _cache["extractor"] = extractor
    _cache["test_ds"]   = test_ds
    return rs, extractor, test_ds


# ============================================================
# Gallery: sample 20 test images from selected dataset
# ============================================================
def load_gallery(dataset_name):
    _, test_ds = _cache.get("test_ds"), None
    test_ds, _ = get_dataset(dataset_name, split="test")
    class_names = DATASET_CLASSES[dataset_name]
    items = []
    for i in range(min(50, len(test_ds))):
        img_t, lbl = test_ds[i]
        pil = tensor_to_pil(img_t)
        items.append((pil, f"[{i}] {class_names[lbl]}"))
    return items


# ============================================================
# Main retrieval function
# ============================================================
def run_retrieval(dataset_name, method, K, query_index):
    try:
        rs, extractor, test_ds = ensure_cache(dataset_name, method)
    except Exception as e:
        print("❌ ERROR:", e)
        return [], f"❌ Error building database: {e}", None

    query_index = int(query_index)
    if query_index >= len(test_ds):
        return [], "❌ Index out of range", None

    query_img, query_label = test_ds[query_index]
    class_names = DATASET_CLASSES[dataset_name]

    try:
        indices, dists = rs.retrieve(query_img, extractor, top_k=int(K))
    except Exception as e:
        print("❌ ERROR:", e)
        return [], f"❌ Retrieval error: {e}", None

    # Query panel
    query_pil = tensor_to_pil(query_img)

    # Results gallery
    results = []
    correct = 0
    for rank, (idx, dist) in enumerate(zip(indices, dists), 1):
        ret_img   = rs.images[idx]
        ret_label = rs.labels[idx]
        is_match  = (ret_label == query_label)
        if is_match:
            correct += 1
        pil     = tensor_to_pil(ret_img)
        caption = f"#{rank} {class_names[ret_label]} {'✅' if is_match else '❌'} d={dist:.3f}"
        results.append((pil, caption))

    precision = correct / int(K)
    stats = (
        f"**Query:** {class_names[query_label]} (index {query_index})   |   "
        f"**Method:** {method}   |   "
        f"**K:** {K}   |   "
        f"**Precision@K:** {precision:.2f}  ({correct}/{K} correct)"
    )
    return results, stats, query_pil


# ============================================================
# Gradio UI
# ============================================================
METHOD_CHOICES = [
    "LBP", "NN", "DNN", "CNN",
    "Novel (GCS)",
    "Fusion",
    "Color Only", "Color + LBP", "Color + CNN",
]

with gr.Blocks(title="Image Retrieval Dashboard", theme=gr.themes.Soft()) as demo:

    gr.Markdown("""
    # 🔍 Image Retrieval Dashboard
    Select a dataset, retrieval method and query image — then click **Retrieve**.
    """)

    # ── Top controls ──────────────────────────────────────────
    with gr.Row():
        dd_dataset = gr.Dropdown(
            choices=["cifar10", "stl10", "mnist"],
            value="cifar10",
            label="📦 Dataset",
            scale=1,
        )
        dd_method = gr.Dropdown(
            choices=METHOD_CHOICES,
            value="CNN",
            label="⚙️ Retrieval Method",
            scale=2,
        )
        sl_k = gr.Slider(
            minimum=1, maximum=20, step=1, value=5,
            label="K (top results)",
            scale=1,
        )
        nb_idx = gr.Number(
            value=0, label="Query Index (test set)",
            precision=0, scale=1,
        )
        btn = gr.Button("🔍 Retrieve", variant="primary", scale=1)

    # ── Query image + stats ───────────────────────────────────
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### Query Image")
            query_out = gr.Image(label="Query", height=160, width=160)
        with gr.Column(scale=4):
            stats_out = gr.Markdown("_Results will appear here after retrieval._")

    # ── Retrieved results ─────────────────────────────────────
    gr.Markdown("### 🖼️ Retrieved Results")
    gallery_out = gr.Gallery(
        label="Top-K Results",
        columns=10,
        height=180,
        object_fit="contain",
    )

    gr.Markdown("---")

    # ── Footer: dataset gallery ───────────────────────────────
    gr.Markdown("### 🗂️ Dataset Preview (first 50 test images) — click index to use as query")
    footer_gallery = gr.Gallery(
        label="Dataset Samples",
        columns=10,
        height=300,
        object_fit="contain",
    )

    # ── Wire up events ────────────────────────────────────────
    def on_retrieve(dataset, method, k, idx):
        results, stats, qimg = run_retrieval(dataset, method, k, idx)
        return results, stats, qimg

    def on_dataset_change(dataset_name):
        return load_gallery(dataset_name)

    def on_gallery_select(evt: gr.SelectData, dataset_name):
        """Clicking a footer image sets its index as query."""
        return evt.index

    btn.click(
        fn=on_retrieve,
        inputs=[dd_dataset, dd_method, sl_k, nb_idx],
        outputs=[gallery_out, stats_out, query_out],
    )

    dd_dataset.change(
        fn=on_dataset_change,
        inputs=[dd_dataset],
        outputs=[footer_gallery],
    )

    footer_gallery.select(
        fn=on_gallery_select,
        inputs=[dd_dataset],
        outputs=[nb_idx],
    )

    # Load default gallery on startup
    demo.load(
        fn=lambda: load_gallery("cifar10"),
        outputs=[footer_gallery],
    )

if __name__ == "__main__":
    demo.launch(share=True)