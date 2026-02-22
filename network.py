import numpy as np

# --- Hyperparameters ---
np.random.seed(42)  # for reproducibility
learning_rate = 0.1
epochs = 1000

# --- Network parameters ---
input_size = 2
hidden_size = 2
output_size = 1

# Random weights in [-0.5, 0.5]
W1 = np.random.uniform(-0.5, 0.5, (input_size, hidden_size))
W2 = np.random.uniform(-0.5, 0.5, (hidden_size, output_size))

# Biases
b1 = 0.5
b2 = 0.7

# --- Activation function ---
def tanh(x):
    return np.tanh(x)

def tanh_derivative(x):
    return 1 - np.tanh(x) ** 2

# --- Training data (XOR example) ---
X = np.array([[0, 0],
              [0, 1],
              [1, 0],
              [1, 1]])
y = np.array([[0], [1], [1], [0]])

# --- Training loop ---
for epoch in range(epochs):
    # Feedforward
    z1 = np.dot(X, W1) + b1
    a1 = tanh(z1)

    z2 = np.dot(a1, W2) + b2
    a2 = tanh(z2)

    # Compute loss (MSE)
    loss = np.mean((y - a2) ** 2)

    # Backpropagation
    error_output = (a2 - y) * tanh_derivative(z2)  # dL/dz2
    dW2 = np.dot(a1.T, error_output)
    db2 = np.sum(error_output)

    error_hidden = np.dot(error_output, W2.T) * tanh_derivative(z1)  # dL/dz1
    dW1 = np.dot(X.T, error_hidden)
    db1 = np.sum(error_hidden)

    # Update weights and biases
    W2 -= learning_rate * dW2
    W1 -= learning_rate * dW1
    b2 -= learning_rate * db2
    b1 -= learning_rate * db1

# --- Print final output ---
z1 = np.dot(X, W1) + b1
a1 = tanh(z1)
z2 = np.dot(a1, W2) + b2
a2 = tanh(z2)

print("Final network output after training:")
print(a2)