import os
import sys
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import numpy as np
import pandas as pd
import pygame
from PIL import Image

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

from NeuralNetwork.NeuralNet import NN
from Visualizer.Viz import NNVisualizer


DATA_DIR = BASE_DIR / "MNIST_Dataset"
OUT_PATH = BASE_DIR / "recordings" / "network-training.gif"

STRUCTURE = [784, 10, 10]
BATCH = 5000
ALPHA = 0.1
FRAMES = 192
SAMPLE_HOLD_FRAMES = 4
FRAME_STRIDE = 41
FRAME_MS = 90


def load_mnist():
    train_data = pd.read_csv(DATA_DIR / "mnist_train.csv").to_numpy()
    test_data = pd.read_csv(DATA_DIR / "mnist_test.csv").to_numpy()

    rng = np.random.default_rng(7)
    rng.shuffle(train_data)

    train_data = train_data.T
    test_data = test_data.T

    y_train = train_data[0]
    x_train = train_data[1:] / 255.0
    y_test = test_data[0]
    x_test = test_data[1:] / 255.0
    return x_train, y_train, x_test, y_test


def capture_frame(surface, max_width=900):
    rgb = pygame.surfarray.array3d(surface)
    image = Image.fromarray(np.transpose(rgb, (1, 0, 2)))

    if image.width > max_width:
        height = round(image.height * max_width / image.width)
        image = image.resize((max_width, height), Image.Resampling.LANCZOS)

    return image.convert("P", palette=Image.Palette.ADAPTIVE, colors=128)


def main():
    OUT_PATH.parent.mkdir(exist_ok=True)
    x_train, y_train, x_test, y_test = load_mnist()

    nn = NN(STRUCTURE)
    nn.rand_params()
    viz = NNVisualizer(STRUCTURE)

    frames = []
    batch_start = 0
    sample_index = 0

    for epoch in range(FRAMES):
        x_batch = x_train[:, batch_start:batch_start + BATCH]
        y_batch = y_train[batch_start:batch_start + BATCH]

        nn.forward_prop(x_batch)
        nn.gradient_descent(x_batch, y_batch, ALPHA)

        acc_train = round(nn.get_accuracy(y_batch) * 100, 1)
        nn.forward_prop(x_test)
        acc_test = round(nn.get_accuracy(y_test) * 100, 1)

        nn.forward_prop(x_train[:, sample_index:sample_index + 1])
        viz.update(
            nn.A,
            nn.W,
            nn.b,
            image=x_train[:, sample_index],
            label=y_train[sample_index],
            train_acc=acc_train,
            test_acc=acc_test,
        )
        frames.append(capture_frame(viz.screen))

        batch_start = (batch_start + BATCH) % x_train.shape[1]
        if (epoch + 1) % SAMPLE_HOLD_FRAMES == 0:
            sample_index = (sample_index + FRAME_STRIDE) % x_train.shape[1]

    viz.close()
    frames[0].save(
        OUT_PATH,
        save_all=True,
        append_images=frames[1:],
        duration=FRAME_MS,
        loop=0,
        optimize=True,
    )
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()
