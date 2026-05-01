import numpy as np
import pandas as pd
from NeuralNetwork.NeuralNet import NN
from Visualizer.Viz import NNVisualizer
import keyboard
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

train_data = pd.read_csv(BASE_DIR / "MNIST_Dataset" / "mnist_train.csv")
test_data = pd.read_csv(BASE_DIR / "MNIST_Dataset" / "mnist_test.csv")

params_path = str(BASE_DIR / "Params") + "/"
params_file_name = "MNIST"

train_data = np.array(train_data)
test_data = np.array(test_data)

m, n = train_data.shape # m training examples, n pixels + 1
np.random.shuffle(train_data)

train_data = train_data.T
Y_train = train_data[0]
X_train = train_data[1:n] / 255.0

test_data = test_data.T
Y_test = test_data[0]
X_test = test_data[1:n] / 255.0

STRUCTURE = [n - 1, 10, 10]
LOG_DELIMITER = ";"

nn  = NN(STRUCTURE)
nn.rand_params()
viz = NNVisualizer(STRUCTURE)

i = 0
X = X_train
Y = Y_train
alpha = 0.1
BATCH = 5000
batch_start = 0
epoch = 0

best_test_acc = 0

while viz.is_open():
    X_batch = X[:, batch_start:batch_start + BATCH]
    Y_batch = Y[batch_start:batch_start + BATCH]
    nn.forward_prop(X_batch)
    nn.gradient_descent(X_batch, Y_batch, alpha)
    batch_start = (batch_start + BATCH) % X.shape[1]

    acc_train = round(nn.get_accuracy(Y_batch) * 100, 1)

    nn.forward_prop(X_test)
    acc_test = round(nn.get_accuracy(Y_test) * 100, 1)
    if acc_test > best_test_acc:
        best_test_acc = acc_test
        logs = "Accuracy" + LOG_DELIMITER + str(acc_test) + LOG_DELIMITER + "Structure" + LOG_DELIMITER + str(STRUCTURE)
        nn.store_params(params_path, params_file_name, logs, LOG_DELIMITER)

    if keyboard.is_pressed("l"):
        nn.load_params(params_path, params_file_name, LOG_DELIMITER)

    if epoch % 10 == 0:
        print("Epoch: ", epoch, "   Accuracy [training data]: ", acc_train, "%", " Accuracy [test data]: ", acc_test, "%", " Best: [test data]: ", best_test_acc, "%")

    drawing = viz.get_drawing()
    if drawing is not None:
        nn.forward_prop(drawing.reshape(-1, 1))
        viz.update(nn.A, nn.W, nn.b,
                   image=drawing,
                   label=None,
                   train_acc=acc_train,
                   test_acc=acc_test)
    else:
        nn.forward_prop(X[:, i:i+1])
        viz.update(nn.A, nn.W, nn.b,
                   image=X[:, i],
                   label=Y[i],
                   train_acc=acc_train,
                   test_acc=acc_test)
    i = (i + viz.poll_arrow()) % X.shape[1]
    if viz.pop_reset():
        nn.rand_params()
        batch_start = 0
        epoch = 0

    epoch += 1

viz.close()
