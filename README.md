# Multi-Layer Perceptron

A small from-scratch multilayer perceptron trained on MNIST, with a live (vibe-coded) Pygame visualizer for the network activations, prediction confidence, and training/test accuracy.

The main demo trains a `[784, 10, 10]` neural network on handwritten digits and lets you step through MNIST examples or draw your own digit directly into the visualizer.

<p align="center">
  <img src="recordings/network-training.gif" width="90%" alt="Network visualizer training on MNIST examples">
</p>

---

## How it works

The project is built as a minimal neural-network stack:

1. Define any fully connected network structure, such as `[784, 10, 10]`, in `NeuralNetwork/NeuralNet.py`.
2. Load MNIST train and test CSV files.
3. Normalize 28x28 digit pixels into `[0, 1]` inputs.
4. Initialize dense layer weights with He-style scaling.
5. Run forward propagation with ReLU hidden layers and a softmax output.
6. Backpropagate cross-entropy gradients through the network.
7. Update weights and biases with mini-batch gradient descent.
8. Store and load parameter sets from `Params/`.
9. Render the digit, prediction, confidence, weights, activations, and accuracy curves live.

---

## Visualizer

`Visualizer/Viz.py` opens an interactive Pygame window with:

| Panel | Purpose |
|---|---|
| Digit canvas | Shows the current MNIST sample or your hand-drawn input |
| Network view | Displays compressed input nodes, hidden units, output units, weights, and activations |
| Prediction badge | Shows the predicted digit and confidence |
| Accuracy plot | Tracks training and test accuracy during the run |

Press `l` while the app is running to load the saved parameters from `Params/`.

---

## Repository structure

```text
MultiLayerPerceptron/
|-- MNIST.py                # main training loop and visualizer entry point
|-- NeuralNetwork/
|   `-- NeuralNet.py        # reusable dense neural network class
|-- Visualizer/
|   `-- Viz.py              # Pygame visualizer
|-- Params/                 # saved best MNIST weights and biases
|-- MNIST_Dataset/          # local MNIST CSV files, ignored by Git
|-- recordings/             # GIF captures for the README
|-- scripts/                # small project utilities
|-- requirements.txt        # Python dependencies
`-- README.md
```

---

## Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Place the MNIST CSV files here:

```text
MNIST_Dataset/mnist_train.csv
MNIST_Dataset/mnist_test.csv
```

Run the visual trainer:

```bash
python MNIST.py
```

Record the README GIF:

```bash
python scripts/record_training_gif.py
```

---

## Notes

The MNIST CSV files are not committed because they are large generated data files. The saved parameter files in `Params/` are tracked, so the project can keep a known good model state without storing the full dataset.

The current script uses a compact network by default:

```python
STRUCTURE = [784, 10, 10]
```

Change `STRUCTURE`, `alpha`, or `BATCH` in `MNIST.py` to experiment with wider networks, different learning rates, and different mini-batch sizes. The `NN` class builds its weight and bias arrays from the structure list, and includes `store_params()` / `load_params()` helpers for saving and restoring trained parameters.
