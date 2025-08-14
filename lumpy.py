# Basic improt statements
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time

np.random.seed(int(time.time()))

# Importing train and test files (CSV)
train, test = None, None
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        if filename == 'train.csv':
            train = pd.read_csv(os.path.join(dirname, filename))
        elif filename == 'test.csv':
            test = pd.read_csv(os.path.join(dirname, filename))

### Local file loading
train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')

# Splitting labe and features
# Since range of pixel activation is 0-255, we will normalize it to 0-1
labels = train['label'].values
features = train.drop('label', axis=1).values/255
X_test = test.values/255

fig, axes = plt.subplots(5, 5, figsize=(5, 6))
idx = np.random.randint(0, features.shape[0], 25)
for i in range(len(idx)):
    axes[i//5, i%5].imshow(features[idx[i]].reshape(28, 28), cmap='gray')
    axes[i//5, i%5].set_title(labels[idx[i]])
    axes[i//5, i%5].axis('off')
    
class NeuralNetwork:
    def __init__(self, input, hidden_dim = 128, epochs = 500, learning_rate = 0.01):
        '''
        input: Input of data for MNIST
        hidden_dim: Dimenssion of hidden layer
        '''
        
        self.input = input.drop('label', axis=1).values/255
        self.y = input['label'].values
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.hidden_layer_dim = hidden_dim
        
        self.input_layer_dim = self.input.shape[1]
        self.output_layer_dim = 10
        
        self.weights = [
            np.random.randn(self.input_layer_dim, self.hidden_layer_dim) * self.learning_rate,
            np.random.randn(self.hidden_layer_dim, self.hidden_layer_dim) * self.learning_rate,
            np.random.randn(self.hidden_layer_dim, self.output_layer_dim) * self.learning_rate
            ]
        self.biases = [
            np.random.randn(1, self.hidden_layer_dim),
            np.random.randn(1, self.hidden_layer_dim),
            np.random.randn(1, self.output_layer_dim)
            ]
    
    def ReLU(self, x):
        return np.maximum(0, x)
    
    def dReLU(self, x):
        return np.where(x > 0, 1, 0)
    
    
    def train(self):
        for j in range(self.epochs):
            correct = 0
            for i, row in enumerate(self.input):
                a1 = row.reshape(1, -1)
                z1 = np.matmul(a1, self.weights[0]) + self.biases[0]
                
                a2 = self.ReLU(z1)
                z2 = np.matmul(a2, self.weights[1]) + self.biases[1]
                
                a3 = self.ReLU(z2)
                z3 = np.matmul(a3, self.weights[2]) + self.biases[2]
                
                a4 = self.softmax(z3)
                
                # Converting to OHE
                y_true = np.zeros((1, self.output_layer_dim))
                y_true[0, self.y[i]] = 1
                
                if np.argmax(a4) == self.y[i]:
                    correct += 1
            
                loss = self.cross_entropy_loss(a4, np.array([self.y[i]]))
                self.backpropagation(a4, y_true, z3, a3, z2, a2, z1, a1)
            
            with open('AvsL.txt', 'a') as f:
                f.write(f'Epoch {j+1} \tTrain Accuracy {(correct/self.input.shape[0])*100:5f}% \tLoss {loss:5f}\n')

            print(f'Epoch {j+1} \tTrain Accuracy {(correct/self.input.shape[0])*100:5f}% \tLoss {loss:5f}', flush=True)
        return self.weights, self.biases

    def backpropagation(self, a4, y, z3, a3, z2, a2, z1, a1):
        m = self.input_layer_dim
        dZ3 = (a4 - y)
        dW3 = np.matmul(a3.T, dZ3) / m
        db3 = np.sum([dZ3], axis=0) / m
        
        dZ2 = np.matmul(dZ3, self.weights[2].T) * self.dReLU(z2)
        dW2 = np.matmul(a2.T, dZ2) / m
        db2 = np.sum([dZ2], axis=0) / m
        
        dZ1 = np.matmul(dZ2, self.weights[1].T) * self.dReLU(z1)
        dW1 = np.matmul(a1.T, dZ1) / m
        db1 = np.sum([dZ1], axis=0) / m
        
        self.update_weights(dW1, db1, dW2, db2, dW3, db3)
    
    def update_weights(self, dW1, db1, dW2, db2, dW3, db3):
        # Checking Shapes
        self.weights[0] = self.weights[0] - dW1 * self.learning_rate
        self.biases[0] = self.biases[0] - db1 * self.learning_rate
        
        self.weights[1] = self.weights[1] - dW2 * self.learning_rate
        self.biases[1] = self.biases[1] - db2 * self.learning_rate
        
        self.weights[2] = self.weights[2] - dW3 * self.learning_rate
        self.biases[2] = self.biases[2] - db3 * self.learning_rate
    
    def cross_entropy_loss(self, y_pred, y_true):
        m = y_true.shape[0]
        log_likelihood = -np.log(y_pred[range(m), y_true])
        loss = np.sum(log_likelihood) / m
        return loss

    def softmax(self, z):
        exp_z = np.exp(z - np.max(z))
        return exp_z / exp_z.sum(axis=1, keepdims=True)

NN_test = NeuralNetwork(train, 64, 250, 0.01)

W, B = NN_test.train()

x = None
with open('AvsL.txt', 'r') as f:
    x = f.read().split('\n')

for i, row in enumerate(x):
    x[i] = row.split(' \t')

x = x[:-1]

for i, row in enumerate(x):
    x[i] = [int(x[i][0].lstrip('Epoch ')), float(x[i][1].lstrip('Train Accuracy ').rstrip('%')), float(x[i][2].lstrip('Loss '))]

with open('AvsL.csv', 'w') as f:
    for row in x:
        f.write(f'{row[0]},{row[1]},{row[2]}\n')
        
AvsL = pd.read_csv('AvsL.csv', names=['Epoch', 'Accuracy', 'Loss'])

fig, axes = plt.subplots(1, 2, figsize=(20, 4))
axes[0].plot(AvsL['Epoch'], AvsL['Accuracy'])
axes[0].set_title('Accuracy')
axes[1].plot(AvsL['Epoch'], AvsL['Loss'], color='red')
axes[1].set_title('Loss')
plt.show()

with open('W.csv', 'w') as f:
    for i in range(3):
        for row in W[i]:
            for val in row:
                f.write(f'{val},')
            f.write('\n')

with open('B.csv', 'w') as f:
    for i in range(3):
        for row in B[i]:
            for val in row:
                f.write(f'{val},')
            f.write('\n')

class validate:
    def __init__(self, weights, biases, test):
        self.weights = weights
        self.biases = biases
        self.input = test.values/255
        self.output_layer_dim = 10
        
        self.input_layer_dim = self.input.shape[1]
        
    def test(self):
        pred = []
        for i, row in enumerate(self.input):
            a1 = row.reshape(1, -1)
            z1 = np.matmul(a1, self.weights[0]) + self.biases[0]
            
            a2 = self.ReLU(z1)
            z2 = np.matmul(a2, self.weights[1]) + self.biases[1]
                
            a3 = self.ReLU(z2)
            z3 = np.matmul(a3, self.weights[2]) + self.biases[2]
                
            a4 = self.softmax(z3)
            
            pred.append(np.argmax(a4))
        return pred

    def ReLU(self, x):
        return np.maximum(0, x)
    
    def cross_entropy_loss(self, y_pred, y_true):
        m = y_true.shape[0]
        log_likelihood = -np.log(y_pred[range(m), y_true])
        loss = np.sum(log_likelihood) / m
        return loss

    def softmax(self, z):
        exp_z = np.exp(z - np.max(z))
        return exp_z / exp_z.sum(axis=1, keepdims=True)

testingVal = validate(W, B, test)
pred = testingVal.test()

num_batches = 5
batch_size = 10

for batch_num in range(num_batches):
    fig, axes = plt.subplots(1, batch_size, figsize=(10, 3))
    
    for i in range(batch_size):
        idx = batch_num * batch_size + i
        if idx < len(X_test):
            row = X_test[idx]
            axes[i].imshow(row.reshape(28, 28), cmap='gray')
            axes[i].set_title(pred[idx])
            axes[i].axis('off')
        else:
            axes[i].axis('off')
    
    plt.tight_layout()
    plt.show()