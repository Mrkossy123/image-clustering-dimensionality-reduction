# Image Clustering and Dimensionality Reduction with ResNet50 Features

This repository contains a Jupyter Notebook implementation of an image analysis project focused on **feature extraction**, **dimensionality reduction**, and **unsupervised clustering**.

The project starts from a binary image dataset with the following classes:

- **unpleasant**
- **pleasant**

Instead of training a classifier directly on the raw images, the notebook first extracts deep visual features using a pretrained **ResNet50** model and then compares multiple dimensionality reduction and clustering strategies.

---

## Project Objective

The main goal of this project is to investigate how well different **low-dimensional representations** of image data support **unsupervised clustering**.

More specifically, the project:

1. Loads and preprocesses labeled images
2. Extracts deep image features using **ResNet50**
3. Reduces the dimensionality of those features using:
   - **PCA**
   - **LLE**
   - **Autoencoders**
4. Applies clustering algorithms to the reduced representations:
   - **KMeans (Euclidean distance)**
   - **KMeans (Cosine distance)**
   - **Agglomerative Clustering**
5. Evaluates clustering performance using:
   - **Purity**
   - **F-measure**
   - **Silhouette Score**

Although clustering is an **unsupervised** task, the true class labels are used afterward only for evaluation.

---

## Methodology Overview

The notebook is organized into the following major stages:

### 1. Image Loading and Preprocessing
- Images are read from class-specific folders
- All images are resized to **50x50**
- Images are converted to NumPy arrays
- Pixel values are normalized
- Labels are encoded numerically:
  - `unpleasant -> 0`
  - `pleasant -> 1`

### 2. Feature Extraction with ResNet50
A pretrained **ResNet50** model is used as a fixed feature extractor:

- `weights="imagenet"`
- `include_top=False`
- `input_shape=(50, 50, 3)`

The convolutional output is passed through **Global Average Pooling**, producing compact high-level feature vectors for every image.

### 3. Dimensionality Reduction
The extracted ResNet50 features are projected into lower-dimensional spaces using three different approaches:

- **PCA**
- **Locally Linear Embedding (LLE)**
- **Autoencoders**

The notebook evaluates the following reduced dimensions:

- `M = 2`
- `M = 3`
- `M = 5`
- `M = 10`
- `M = 20`

### 4. Clustering
The reduced feature representations are then clustered using:

- **KMeans with Euclidean distance**
- **KMeans with Cosine distance**
- **Agglomerative Clustering**

The number of clusters is tested for:

- `k = 2` to `k = 10`

### 5. Evaluation
For each clustering experiment, the following metrics are computed:

- **Purity**
- **F-measure**
- **Silhouette Score**

The notebook selects the **best k** according to the **highest silhouette score**.

---

## Feature Extraction

### ResNet50 Backbone
The project uses **ResNet50 pretrained on ImageNet** to transform raw images into deep feature representations.

This approach has two main advantages:

- It avoids training a deep network from scratch
- It produces semantically rich image descriptors that are more suitable for clustering than raw pixels

After preprocessing with `preprocess_input`, the images are passed through the frozen ResNet50 convolutional backbone.  
Then, **Global Average Pooling** is applied to convert feature maps into fixed-length vectors.

---

## Dimensionality Reduction Methods

## 1. PCA
**Principal Component Analysis (PCA)** is used as a linear dimensionality reduction technique.

It projects the extracted ResNet features into lower-dimensional subspaces while preserving as much variance as possible.

The notebook computes PCA projections for:

- 2D
- 3D
- 5D
- 10D
- 20D

In addition, 2D and 3D projections are visualized using scatter plots.

---

## 2. LLE
**Locally Linear Embedding (LLE)** is used as a nonlinear manifold learning method.

LLE tries to preserve local neighborhood structure in the embedded space, which can be useful when the data lies on a nonlinear manifold.

Notebook settings:
- `n_neighbors = 15`
- Tested dimensions: `2, 3, 5, 10, 20`

The notebook also visualizes:
- 2D LLE projection
- 3D LLE projection

---

## 3. Autoencoders
The notebook also uses **deep autoencoders** for nonlinear dimensionality reduction.

Architecture characteristics:
- Input layer = ResNet feature dimension
- Hidden layers:
  - `256` neurons
  - `128` neurons
- Bottleneck layer = latent representation of size:
  - `2`
  - `3`
  - `5`
  - `10`
  - `20`
- Symmetric decoder
- Activation: `sigmoid`
- Optimizer: `SGD`
- Loss: `binary_crossentropy`
- Epochs: `10`

The encoded bottleneck representation is then used as input for clustering.

---

## Clustering Methods

## 1. KMeans with Euclidean Distance
Standard **KMeans** from scikit-learn is applied to the reduced feature spaces.

This experiment is repeated for:
- PCA representations
- LLE representations
- Autoencoder representations

For each dimensionality setting, the notebook tests values of `k` from `2` to `10`.

---

## 2. KMeans with Cosine Distance
The notebook also explores **KMeans with cosine distance** using the `pyclustering` library.

Important implementation details:
- KMeans++ initialization is used
- A custom **cosine distance** function is defined
- Experiments are run on:
  - PCA representations
  - LLE representations

This section studies whether angular similarity gives better clustering behavior than Euclidean distance.

> Note: In the current notebook, cosine-based KMeans is applied to **PCA** and **LLE** embeddings, but not to the autoencoder embeddings.

---

## 3. Agglomerative Clustering
The notebook further evaluates **Agglomerative Clustering** using:

- `metric="euclidean"`
- `linkage="ward"`

This method is applied to:
- PCA representations
- LLE representations
- Autoencoder representations

As with KMeans, the number of clusters is varied from `2` to `10`.

---

## Evaluation Metrics

The clustering quality is assessed with three metrics.

### 1. Purity
Purity measures how homogeneous the clusters are with respect to the true labels.

Higher purity means that each cluster contains mostly samples from one class.

### 2. F-measure
The notebook computes **F1-score (micro average)** between the true labels and cluster assignments.

This offers an additional performance indicator, although cluster labels should always be interpreted carefully in unsupervised learning.

### 3. Silhouette Score
Silhouette score measures how well-separated and compact the clusters are.

This is the metric used in the notebook to determine the **best k** for each experiment.

---

## Dataset Structure

The notebook expects the training dataset to be organized like this:

```bash
project-folder/
│
├── Project2.ipynb
└── train-images/
    └── train/
        ├── unpleasant/
        └── pleasant/
