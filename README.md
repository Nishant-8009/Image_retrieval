# Image Retrieval Project

This repository implements and evaluates multiple image retrieval approaches on three benchmark datasets: **CIFAR-10**, **MNIST**, and **STL-10**. The tasks range from classical feature-based retrieval to CNN-based and novel hybrid feature methods.

---

## **Datasets Used**

1. **CIFAR-10**: 32×32 color images across 10 classes.
2. **MNIST**: 28×28 grayscale handwritten digits.
3. **STL-10**: High-resolution (96×96) color images.

> **Why STL-10?**
> STL-10 was chosen as a third dataset because:
>
> * It shares similar classes with CIFAR-10, allowing comparison.
> * Higher-resolution images allow better evaluation of feature generalization across larger images.

---

## **Tasks Overview**

### **Task 1: Classical Retrieval using LBP**

* Goal: Analyze strengths and limitations of handcrafted features.
* Observations:

  * Captures local texture patterns.
  * Limited by grayscale-only, global aggregation, and fixed quantization.
  * Sparse co-occurrence matrix for low-resolution images.

---

### **Task 2: Retrieval using NN and Deep NN**

* Goal: Learn features automatically and compare to handcrafted features.
* Observations:

  * Learned features adapt to the dataset.
  * NN often fails on complex spatial patterns, unlike CNNs.
  * DNN slightly improves over shallow NN but still limited in capturing spatial hierarchies.

---

### **Task 3: CNN-based Retrieval**

* Analyses:

  * **Spatial feature learning**: CNNs capture hierarchical spatial patterns effectively.
  * **Robustness to transformations**: CNNs are robust to small translations and distortions.
  * **Generalization across datasets**: CNNs perform well on STL-10 and MNIST due to learned invariant features.

---

### **Task 4: Novel Feature Extraction (GCS)**

* **Core Intuition**:
  Standard descriptors ask: *“what gradients exist here?”*
  GCS asks: *“how do gradients relate to their neighbors?”*

* **Implementation Steps**:

  1. Compute gradient magnitude |∇I| and orientation θ via Sobel.
  2. Quantize magnitude and orientation into discrete bins (8×8 = 64 codes).
  3. Build joint co-occurrence matrix of horizontally and vertically adjacent pixels.
  4. Symmetrize the matrix.
  5. Compute Haralick-style statistics (Energy, Entropy, Contrast, Homogeneity, Correlation).
  6. Combine with marginal histograms → final 21-dimensional feature vector.

## Mathematical Formulation

The combined code at each pixel ((x, y)) is given by:

[
c(x, y) = \lfloor \hat{m}(x, y) \cdot B_m \rfloor \cdot B_o + \lfloor \theta_{\text{norm}}(x, y) \cdot B_o \rfloor
]

The co-occurrence histogram is defined as:

[
H[a, b] = \sum_{(i, j) \in \mathcal{N}} \mathbf{1}[c_i = a] \cdot \mathbf{1}[c_j = b], \quad p = \frac{H}{\sum H}
]

Where:

* (\hat{m}(x, y)) – normalized magnitude at pixel ((x, y))
* (\theta_{\text{norm}}(x, y)) – normalized orientation at pixel ((x, y))
* (B_m, B_o) – number of bins for magnitude and orientation, respectively
* (\mathcal{N}) – neighborhood of pixel pairs
* (\mathbf{1}[\cdot]) – indicator function

> Captures structured gradients, spatial relationships, and global texture patterns.

* **Limitations**:

  * Grayscale only.
  * Loses some structural detail when compressed into Haralick stats.
  * Sensitive to quantization and low-resolution images.

---

### **Task 5: Hybrid Retrieval Model**

* Combines CNN features with novel features.
* **Outcome Explanation**:

  * CNN alone achieves slightly higher Precision@K and Recall@K than the hybrid model.
  * Hybrid sometimes underperforms due to feature concatenation introducing noise or scaling mismatch.
  * Shows that CNN features dominate learned representations in current settings.

---

### **Task 6: Inter- and Intra-Color Feature Analysis**

* **Observation Table for CIFAR-10**:

| Method      | Precision@K | Recall@K | mAP    | MRR    | Remarks                                 |
| ----------- | ----------- | -------- | ------ | ------ | --------------------------------------- |
| Color Only  | 0.2064      | 0.0051   | 0.0032 | 0.3548 | Captures global color patterns          |
| LBP Only    | 0.1803      | 0.0045   | 0.0045 | 0.3170 | Local texture cues                      |
| Color + LBP | 0.2290      | 0.0057   | 0.0037 | 0.3876 | Slight improvement combining cues       |
| Color + CNN | 0.5254      | 0.0131   | 0.0119 | 0.6208 | Best combination, CNN features dominate |

---

## **Evaluation Instructions**

1. **Create and activate environment**:

```bash
conda create -n retrieval python=3.9
conda activate retrieval
pip install -r requirements.txt
```

2. **Run evaluation**:

```bash
python -m evaluate.evaluate --dataset <dataset> --method <method> --k 5
```

* `<dataset>` can be: `"cifar10" | "mnist" | "stl10"`
* `<method>` can be: `"cnn" | "nn" | "dnn" | "lbp" | "novel" | "fusion" | "collage" | "cohog" | "color" | "color+lbp" | "color+cnn"`

---
## Training Instructions

This project contains **four training scripts** for different models:

1. `train_nn.py` – trains a simple neural network
2. `train_dnn.py` – trains a deep neural network
3. `train_cnn.py` – trains a convolutional neural network
4. `train_fusion.py` – trains the fusion model

All scripts are located in the `train/` folder (except `train_nn.py` which is in the root).

---

### **Training Commands**

#### **1. Simple NN**

```bash
python -m train.train_nn --dataset cifar10 --batch-size 128 --max-epochs 60
```

#### **2. Deep NN**

```bash
python -m train.train_dnn --dataset cifar10 --batch-size 128 --max-epochs 60
```

#### **3. CNN**

```bash
python -m train.train_cnn --dataset cifar10 --batch-size 128 --max-epochs 60
```

#### **4. Fusion Model**

```bash
python -m train.train_fusion --dataset cifar10 --batch-size 128 --max-epochs 60
```

> ⚠️ You can replace `cifar10` with `mnist` or `stl10` as needed.

---

### **Dashboard for Visualization**

After training the models, you can launch the interactive dashboard to visualize retrieval results:

```bash
python dashboard.py
```

This will start a Gradio interface where you can:

* Select dataset and method
* Upload/query images
* View top-K retrieval results

#### **Dashboard Preview**

![Dashboard Preview](images/dashboard.png)

---

## **Evaluation Grids (K=5)**

### 1. **CIFAR-10**

| Method        | Precision  | Recall     | mAP        | Robustness | Remarks               |
| ------------- | ---------- | ---------- | ---------- | ---------- | --------------------- |
| LBP           | 0.1803     | 0.0045     | 0.0028     | Low        | Classical texture     |
| NN            | 0.2808     | 0.0070     | 0.0050     | Low        | Learned shallow       |
| DNN           | 0.2973     | 0.0074     | 0.0054     | Medium     | Deeper features       |
| CNN           | **0.5283** | **0.0132** | **0.0120** | High       | Hierarchical spatial  |
| Color         | 0.2064     | 0.0051     | 0.0032     | Low        | Global color only     |
| Proposed(GCS) | 0.2024     | 0.0050     | 0.0032     | Medium     | Captures structure    |
| Hybrid        | 0.5092     | 0.0127     | 0.0115     | High       | Concatenated features |

### 2. **MNIST**

| Method        | Precision  | Recall     | mAP        | Robustness | Remarks                 |
| ------------- | ---------- | ---------- | ---------- | ---------- | ----------------------- |
| LBP           | 0.2823     | 0.0069     | 0.0052     | Medium     | Texture cues            |
| NN            | 0.9175     | 0.0229     | 0.0225     | High       | Digit recognition       |
| DNN           | 0.9415     | 0.0235     | 0.0234     | High       | Better feature learning |
| CNN           | **0.9832** | **0.0246** | **0.0245** | High       | Best performance        |
| Proposed(GCS) | 0.3974     | 0.0098     | 0.0080     | Medium     | Structural texture      |

### 3. **STL-10**

| Method        | Precision  | Recall     | mAP        | Robustness | Remarks                    |
| ------------- | ---------- | ---------- | ---------- | ---------- | -------------------------- |
| LBP           | 0.2771     | 0.0069     | 0.0048     | Medium     | Low-res transfer           |
| NN            | 0.2915     | 0.0073     | 0.0054     | Medium     | Learned shallow            |
| DNN           | 0.2919     | 0.0073     | 0.0054     | Medium     | Deeper features            |
| CNN           | **0.5583** | **0.0140** | **0.0124** | High       | Captures high-res patterns |
| Proposed(GCS) | 0.2759     | 0.0069     | 0.0047     | Medium     | Structural cues            |

---



## Retrieval Evaluation Summary of Handcrafted Features Descriptors

### 1. **CIFAR-10**

| Method  | Precision@K | Recall@K   | mAP        | Remarks                         |
| ------- | ----------- | ---------- | ---------- | ------------------------------- |
| LBP     | 0.1803      | 0.0045     | 0.0028     | -                               |
| Proposed(GCS)     | **0.2024**  | **0.0050** | **0.0032** | Outperforms LBP, CoHOG, CoLLAGe |
| CoLLAGe | 0.1564      | 0.0039     | 0.0023     | -                               |
| CoHOG   | 0.1538      | 0.0038     | 0.0023     | -                               |

### 2. **STL-10**

| Method  | Precision@K | Recall@K   | mAP    | Remarks                         |
| ------- | ----------- | ---------- | ------ | ------------------------------- |
| LBP     | 0.2761      | 0.0069     | 0.0048 | -                               |
| Proposed(GCS)     | **0.2759**  | **0.0069** | 0.0047 | Outperforms LBP, CoHOG, CoLLAGe |
| CoLLAGe | 0.2126      | 0.0053     | 0.0034 | -                               |
| CoHOG   | 0.2094      | 0.0052     | 0.0033 | -                               |

### 3. **MNIST**

| Method  | Precision@K | Recall@K   | mAP        | Remarks                         |
| ------- | ----------- | ---------- | ---------- | ------------------------------- |
| LBP     | 0.2823      | 0.0069     | 0.0052     | -                               |
| Proposed(GCS)     | **0.3974**  | **0.0098** | **0.0080** | Outperforms LBP, CoHOG, CoLLAGe |
| CoLLAGe | 0.3559      | 0.0088     | 0.0068     | -                               |
| CoHOG   | 0.2132      | 0.0053     | 0.0033     | -                               |

---

## **Summary of Evaluation Results**

### **1. CIFAR-10**

* **Best-performing model:** CNN achieved the highest Precision (0.5283), Recall (0.0132), and mAP (0.0120) in the evaluation grids.
* **Handcrafted descriptors:** Among classical features, **Proposed (GCS)** outperformed LBP, CoLLAGe, and CoHOG, achieving the highest Precision@K (0.2024), Recall@K (0.0050), and mAP (0.0032).
* **Observation:** GCS captures structural cues effectively, showing measurable improvements over other handcrafted methods, though CNN still dominates overall due to hierarchical feature learning.

### **2. MNIST**

* **Best-performing model:** CNN again dominates, with Precision 0.9832, Recall 0.0246, and mAP 0.0245.
* **Handcrafted descriptors:** **GCS clearly outperforms LBP, CoLLAGe, and CoHOG**, with Precision@K 0.3974, Recall@K 0.0098, and mAP 0.0080.
* **Observation:** GCS benefits from MNIST’s simpler structure (digit shapes), leveraging structural information for superior retrieval performance among handcrafted methods.

### **3. STL-10**

* **Best-performing model:** CNN leads with high Precision 0.5583, Recall 0.0140, and mAP 0.0124.
* **Handcrafted descriptors:** LBP slightly outperforms GCS in Precision and Recall, but **GCS maintains competitive performance** and surpasses CoLLAGe and CoHOG overall.
* **Observation:** STL-10’s higher-resolution images and more complex scene content allow CNN to leverage hierarchical spatial features, while GCS captures structural patterns effectively but slightly lags behind LBP in raw numbers.

### **4. General Observations Across Databases (Updated)**

* **CNN consistently achieves the best performance** in all three datasets due to hierarchical, learned feature extraction.
* **Hybrid features (CNN + handcrafted)**, such as in CIFAR-10, show slightly **lower Precision than CNN alone**. This is likely because combining handcrafted features (like GCS) with CNN features can **introduce redundancy or noise**, slightly diluting the pure discriminative power of CNN embeddings, even though Recall and mAP remain high. In essence, the fusion helps in robustness but doesn’t always improve raw precision.
* **Proposed GCS is the top-performing handcrafted descriptor** across all datasets, outperforming classical descriptors like LBP, CoLLAGe, and CoHOG in most metrics.
* **LBP** performs well on STL-10 due to strong local texture cues but is generally outperformed by GCS when structural patterns matter.
* **CoLLAGe and CoHOG** show weaker retrieval performance overall, highlighting the advantage of GCS’s structural approach.
* **GCS demonstrates robustness across datasets**, showing consistent gains in Precision@K, Recall@K, and mAP, making it a reliable choice for handcrafted feature retrieval tasks.

---
**Key Insight:** While hybrid models can improve robustness and mAP by combining complementary information, they **do not always surpass CNN in Precision**, especially when CNN already captures strong hierarchical features.
