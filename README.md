# AlphaNet: Neuromorphic Action Recognition on GPU

AlphaNet is a high-performance Spiking Neural Network (SNN) framework optimized for action recognition on GPUs using JAX and Flax. It explores the intersection of biological plausibility (GIF neurons) and computational efficiency (BitNet b1.58 quantification).

## 🚀 Key Features
- **GPU Acceleration**: Built on JAX for high-throughput training and inference.
- **Advanced Neuron Models**: Implements LIF (Leaky Integrate-and-Fire) and GIF (Generalized Integrate-and-Fire) with bio-mimetic adaptation.
- **Quantum-Inspired Layers**: Features a "Quantum Wave" projection layer for enhanced feature separability.
- **Efficient Architecture**: Utilizes BitNet b1.58 (ternary weights) to minimize memory footprint.

## 📂 Repository Structure

| Directory | Description |
| :--- | :--- |
| `alphanet` | Baseline architecture using standard LIF neurons. |
| `alphanet_GIF` | Implementation of Generalized Integrate-and-Fire (GIF) neurons. |
| `alphanet_GIF_updated` | Optimized GIF with Temporal Attention readout. |
| `alphanet_GIF_QW` | **State-of-the-Art Model** (99.91%). Adds Sinusoidal Quantum Layer & optimized GIF parameters. |
| `src` | Shared utilities and data loaders. |
| `Article.md` | Detailed scientific report and comparative analysis. |

## 🛠️ Installation

Ensure you have Python 3.8+ and CUDA installed.

```bash
pip install jax[cuda11_pip] -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html
pip install flax optax
```

## ⚡ Usage

### Training
To train a model (e.g., the GIF Quantum Wave variant):

```bash
python alphanet_GIF_QW/main_run.py 
```

### Evaluation
To run evaluation on the test set:

```bash
python alphanet_GIF_QW/evaluate.py
```

### Visualization (Explainability)
To generate attention heatmaps (Grad-CAM) and see what the SNN "sees":

```bash
python alphanet_GIF_QW/heat.py
```
*This produces `vision_ia_alphanet_GIF.mp4`, showing real-time activation maps overlaid on the input video.*

## 🧩 Key Components

- **`main_run.py`**: Training loop with JIT compilation.
- **`data.py`**: **NVIDIA DALI** pipeline. Offloads video decoding (NVDEC) and resizing to the GPU, preventing CPU bottlenecks.
- **`model.py`**: Defines the `QBitSNN` class, integrating BitNet linear layers and GIF neuron dynamics.
- **`heat.py`**: Diagnostic tool for visual verification of model attention.

## 📊 Performance Benchmarks (UCF-101 Subset)

| Architecture | Top-1 Accuracy | Key Innovation |
| :--- | :--- | :--- |
| **AlphaNet GIF QW** | **99.91%** | Quantum Wave Layer + $\tau_m=0.95$ |
| **AlphaNet GIF Updated** | 97.93% | Temporal Attention + GIF |

For a detailed analysis of why the Quantum Wave model performs best, refer to **[Article.md](Article.md)**.

## 🎓 Citation

If you use AlphaNet in your research, please cite:

```bibtex
@software{alphanet2026,
  title={AlphaNet: Quantum-BitNet-SNN for Video Action Recognition GIF},
  author={Franky Cardona},
  year={2026},
  url={https://github.com/frankyemm/alphanet}
}
```

## 📜 License
This project is open-source. See the `LICENSE` file for details.
