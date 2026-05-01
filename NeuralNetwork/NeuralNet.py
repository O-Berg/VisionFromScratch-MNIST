import numpy as np
import json

class NN:
    def __init__(self, structure):
        self.structure = structure
        self.Y = np.zeros((structure[-1], 1))
        self.Z, self.A, self.W, self.b = [], [], [], []

        for i in range(len(self.structure)):
            self.Z.append(np.zeros((structure[i], 1)))
            self.A.append(np.zeros((structure[i], 1)))

        for i in range(len(self.structure) - 1):
            self.W.append(np.zeros((self.structure[i + 1], self.structure[i])))
            self.b.append(np.zeros((self.structure[i + 1], 1)))
    
    def rand_params(self, std_W=None, std_b=0.0):
        for i in range(len(self.W)):
            scale = np.sqrt(2.0 / self.structure[i]) if std_W is None else std_W
            self.W[i] = np.random.randn(*self.W[i].shape) * scale
        for i in range(len(self.b)):
            self.b[i] = np.random.randn(*self.b[i].shape) * std_b

    def ReLU(self, Z):
        return np.maximum(0, Z)
    
    def deriv_ReLU(self, Z):
        return Z > 0
    
    def softmax(self, Z):
        Z -= np.max(Z, axis=0, keepdims=True)
        return np.exp(Z) / np.sum(np.exp(Z), axis=0, keepdims=True)

    def forward_prop(self, X):
        self.Z[0], self.A[0] = X, X
        for i in range(1, len(self.structure)):
            self.Z[i] = self.W[i - 1].dot(self.A[i - 1]) + self.b[i - 1]
            self.A[i] = self.ReLU(self.Z[i]) if i != (len(self.structure) - 1) else self.softmax(self.Z[i])
    
    def get_prediction(self):
        index = np.argmax(self.A[-1], 0)
        confidence = self.A[-1][index, np.arange(self.A[-1].shape[1])]
        return index, confidence

    def get_accuracy(self, Y):
        return np.sum(self.get_prediction()[0] == Y) / Y.size

    def one_hot(self, Y):
        one_hot_Y = np.zeros((Y.size, self.structure[-1]))
        one_hot_Y[np.arange(Y.size), Y] = 1
        return one_hot_Y.T

    def back_prop(self, X, Y):
        one_hot_Y = self.one_hot(Y)
        dZ, dW, db = [], [], []
        dZ.append(self.A[-1] - one_hot_Y)

        for i in reversed(range(len(self.W))):
            if i != len(self.W) - 1:
                dZ.append(self.W[i + 1].T.dot(dZ[-1]) * self.deriv_ReLU(self.Z[i + 1]))
            dW.append(dZ[-1].dot(self.A[i].T))
            db.append(np.sum(dZ[-1], axis=1, keepdims=True))

        dW, db = list(reversed(dW)), list(reversed(db))
        return dW, db

    def gradient_descent(self, X, Y, alpha):
        dW, db = self.back_prop(X, Y)
        for i in range(len(self.W)):
            self.W[i] -= alpha / Y.size * dW[i]
            self.b[i] -= alpha / Y.size * db[i]

    def store_params(self, file_path, file_name, logs, delimeter):
        log_file = file_path + "logs.txt"
        accuracy = float(logs.split(delimeter)[1])
        with open(log_file, 'r') as f:
            prev_logs = f.read()
            prev_stats = prev_logs.split(delimeter)
            prev_accuracy = float(prev_stats[1])
            prev_structure = np.array(prev_stats[3])
        if not (str(prev_structure) == str(self.structure)) or accuracy > prev_accuracy:
            with open(log_file, 'w') as f:
                f.write(logs)
            for i in range(len(self.W)):
                W_file = file_path + file_name + "_W_" + str(i) + ".json"
                with open(W_file, 'w') as f:
                        json.dump(self.W[i].tolist(), f)
            for i in range(len(self.b)):
                b_file = file_path + file_name + "_b_" + str(i) + ".json"
                with open(b_file, 'w') as f:
                        json.dump(self.b[i].tolist(), f)

    def load_params(self, file_path, file_name, delimeter):
        log_file = file_path + "logs.txt"
        with open(log_file, 'r') as f:
            prev_logs = f.read()
            prev_stats = prev_logs.split(delimeter)
            prev_structure = np.array(prev_stats[3])

        if str(prev_structure) == str(self.structure):
            for i in range(len(self.W)):
                W_file = file_path + file_name + "_W_" + str(i) + ".json"
                with open(W_file, 'r') as f:
                    self.W[i] = np.array(json.load(f))
            for i in range(len(self.b)):
                b_file = file_path + file_name + "_b_" + str(i) + ".json"
                with open(b_file, 'r') as f:
                    self.b[i] = np.array(json.load(f))