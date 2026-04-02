import numpy as np

class NeuralNetwork:
    def __init__(self, learning_rate=0.1):
        # Hyperparameters
        self.lr = learning_rate

        # W1 connects 2 inputs to 3 hidden neurons
        self.W1 = np.random.randn(2, 3)
        self.b1 = np.zeros((1, 3))

        # W2 connects 3 hidden neurons to 1 output
        self.W2 = np.random.randn(3, 1)
        self.b2 = np.zeros((1, 1))

    def sigmoid_function(self, x):
        return 1 / (1 + np.exp(-x))

    def sigmoid_derivative(self, s):
        # s is the output of the sigmoid function
        return s * (1 - s)

    def forward(self, X):
        # Hidden Layer
        self.Z1 = np.dot(X, self.W1) + self.b1
        self.A1 = self.sigmoid_function(self.Z1)

        # Output Layer
        self.Z2 = np.dot(self.A1, self.W2) + self.b2
        self.A2 = self.sigmoid_function(self.Z2)
        return self.A2

    def backpropagation(self, X, y):
        # 1. Output Layer Error (The Blame at the end)
        error = self.A2 - y
        dZ2 = error * self.sigmoid_derivative(self.A2)

        # 2. Gradients for W2 and b2
        dW2 = np.dot(self.A1.T, dZ2)
        db2 = np.sum(dZ2, axis=0, keepdims=True)

        # 3. Hidden Layer Error (Passing the blame backward)
        dZ1 = np.dot(dZ2, self.W2.T) * self.sigmoid_derivative(self.A1)

        # 4. Gradients for W1 and b1
        dW1 = np.dot(X.T, dZ1)
        db1 = np.sum(dZ1, axis=0, keepdims=True)

        # 5. Update Weights (Gradient Descent)
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2

# --- Training Execution ---

# Define Data
X = np.array([[0,0], [0,1], [1,0], [1,1]])
y = np.array([[0], [1], [1], [0]])

# Initialize Network
nn = NeuralNetwork(learning_rate=0.5)

# Training Loop
print("Training started...")
for epoch in range(10000):
    output = nn.forward(X)
    nn.backpropagation(X, y)

    if epoch % 2000 == 0:
        loss = np.mean(np.square(y - output))
        print(f"Epoch {epoch} - Loss: {loss:.4f}")

# Final Prediction
print("\nFinal Results:")
print(nn.forward(X))
