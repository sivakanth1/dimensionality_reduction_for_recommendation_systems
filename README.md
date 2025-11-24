# Dimensionality Reduction for Recommendation Systems

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange.svg)](https://jupyter.org/)
[![scikit-learn](https://img.shields.io/badge/sklearn-Latest-green.svg)](https://scikit-learn.org/)
[![Deep Learning](https://img.shields.io/badge/Deep%20Learning-Keras/TensorFlow-red.svg)](https://keras.io/)

> A comparative analysis of dimensionality reduction techniques (PCA, t-SNE, and Autoencoders) for collaborative filtering recommendation systems.

---

## Table of Contents
- [Overview](#overview)
- [Features](#features)
- [Technologies](#technologies)
- [Dataset](#dataset)
- [Methods Compared](#methods-compared)
- [Key Results](#key-results)
- [Installation](#installation)
- [Usage](#usage)
- [Visualizations](#visualizations)
- [Future Work](#future-work)
- [Contributing](#contributing)
- [License](#license)

---

## Overview

This project explores and compares three powerful dimensionality reduction techniques for recommendation systems:
- **PCA (Principal Component Analysis)** - Linear transformation
- **t-SNE (t-Distributed Stochastic Neighbor Embedding)** - Non-linear manifold learning
- **Autoencoders** - Deep learning approach

The goal is to reduce high-dimensional user-item interaction matrices while preserving the essential patterns needed for accurate recommendations.

---

## Features

- **Comparative Analysis**: Side-by-side evaluation of PCA, t-SNE, and Autoencoders
- **Rich Visualizations**: Interactive 2D scatter plots with detailed explanations
- **Performance Metrics**: MSE, Precision, Recall, and Reconstruction Error
- **Deep Learning**: Custom autoencoder architecture for non-linear reduction
- **Educational**: Comprehensive explanations for each technique
- **Reproducible**: Well-documented Jupyter notebook implementation

---

## Technologies

- **Python 3.8+**
- **NumPy** - Numerical computations
- **scikit-learn** - PCA, t-SNE, and evaluation metrics
- **Matplotlib** - Data visualization
- **TensorFlow/Keras** - Autoencoder implementation
- **Jupyter Notebook** - Interactive development environment
- **Google Colab** - Cloud-based execution with GPU support (T4)

---

## Dataset

- **Type**: User-Item Interaction Matrix
- **Samples**: 9,834 users/items
- **Dimensions**: High-dimensional feature space
- **Format**: Normalized numerical data
- **Split**: Train/Test separation for evaluation

---

## Methods Compared

### 1. PCA (Principal Component Analysis)
```python
✓ Linear dimensionality reduction
✓ Captures maximum variance
✓ Fast and computationally efficient
✓ Reduces to 2 components for visualization
```

### 2. t-SNE
```python
✓ Non-linear manifold learning
✓ Preserves local similarities
✓ Excellent for cluster visualization
✓ Perplexity: 30
```

### 3. Autoencoders
```python
✓ Deep neural network approach
✓ Non-linear feature learning
✓ Reduces to 50 dimensions
✓ Flexible architecture
```

---

## Key Results

### Reconstruction Error Comparison

| Method | Reconstruction Error | Performance |
|--------|---------------------|-------------|
| **PCA** | 0.000745 | ⭐⭐⭐⭐⭐ |
| **Autoencoder** | 0.000754 | ⭐⭐⭐⭐⭐ |

### Insights
- ✅ PCA shows slightly lower reconstruction error
- ✅ Both methods demonstrate comparable performance
- ✅ t-SNE reveals clear clustering patterns in user behavior
- ✅ Autoencoders offer more flexibility for complex patterns

---

## Installation

### Prerequisites
```bash
# Python 3.8 or higher
python --version
```

### Clone Repository
```bash
git clone <repository-url>
cd ML_project
```

### Install Dependencies
```bash
pip install numpy pandas scikit-learn matplotlib tensorflow jupyter
```

### Alternative: Google Colab
Simply upload `dimensionality_reduction_for_recommendation_systems.ipynb` to [Google Colab](https://colab.research.google.com/) - all dependencies are pre-installed!

---

## Usage

### Jupyter Notebook
```bash
jupyter notebook dimensionality_reduction_for_recommendation_systems.ipynb
```

### Google Colab
1. Upload `dimensionality_reduction_for_recommendation_systems.ipynb` to [Google Colab](https://colab.research.google.com/)
2. Connect to runtime (T4 GPU recommended)
3. Run all cells sequentially

### Quick Start
```python
# Load data
# X = load_user_item_matrix()

# Apply PCA
from sklearn.decomposition import PCA
pca = PCA(n_components=2)
reduced_pca = pca.fit_transform(X)

# Apply t-SNE
from sklearn.manifold import TSNE
tsne = TSNE(n_components=2, perplexity=30)
reduced_tsne = tsne.fit_transform(X)

# Train Autoencoder
autoencoder = build_autoencoder(input_dim, encoding_dim=50)
autoencoder.fit(X, X, epochs=10)
reduced_ae = encoder.predict(X)
```

---

## Visualizations

The project includes comprehensive visualizations:

### PCA Visualization
- 2D scatter plot showing variance distribution
- Principal components capture maximum data variance

### t-SNE Visualization
- Color-coded cluster representations
- Reveals local similarity structures
- Dense regions indicate user/item groups with similar preferences

### Comparative Plots
- Side-by-side PCA vs Autoencoder reduced data
- Reconstruction error analysis
- Clustering pattern comparisons

---

## Use Cases

This project is applicable to:
- **E-commerce**: Product recommendations
- **Streaming Services**: Movie/music suggestions
- **Social Media**: Content personalization
- **Data Visualization**: High-dimensional data exploration
- **Feature Engineering**: Compressed representations for ML pipelines

---

## Future Work

- [ ] Implement full end-to-end recommendation pipeline
- [ ] Test on larger benchmark datasets (MovieLens, Netflix)
- [ ] Experiment with variational autoencoders (VAE)
- [ ] Add UMAP as additional comparison method
- [ ] Implement hybrid approaches
- [ ] Cross-validation for robust evaluation
- [ ] Real-time recommendation API
- [ ] Performance optimization for production

---

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## License

This project is licensed under the MIT License - see the LICENSE file for details.

---


## Acknowledgments

- scikit-learn team for excellent ML libraries
- TensorFlow/Keras for deep learning framework
- Google Colab for providing free GPU resources
- The open-source community

---

## Contact

For questions or feedback, please reach out via [GitHub Issues](https://github.com/yourusername/repo/issues).

---

**⭐ If you found this project helpful, please give it a star!**
