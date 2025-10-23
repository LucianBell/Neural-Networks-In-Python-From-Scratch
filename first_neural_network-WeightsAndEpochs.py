# training data
inputs = [1, 2, 3, 4]
targets = [2, 4, 6, 8]

w = 0.1              # Initial weight (slope), arbitrary starting value
epochs = 10          # Number of training iterations
learning_rate = 0.1  # Controls how much we adjust the weight each time

# Function that returns the prediction based on the current weight
def predict(i):
    return w * i

# Training the network
for _ in range(epochs):
    # Predict the output for each input
    pred = [predict(i) for i in inputs]

    # Calculate squared errors for each prediction (measuring how far off we are)
    errors = [(p - t) ** 2 for p, t in zip(pred, targets)]

    # Calculate the average of all errors (this is our cost function)
    cost = sum(errors) / len(targets)
    print(f"Weight: {w:.2f}, Cost: {cost:.2f}")

    # Calculate the derivative (slope) of the cost with respect to each prediction
    # This tells us how much each prediction contributed to the total error
    errors_d = [2 * (p - t) for p, t in zip(pred, targets)]

    # Multiply each derivative by its corresponding input to know how each input affects the weight
    weight_d = [e * i for e, i in zip(errors_d, inputs)]

    # Adjust the weight: move it in the direction that reduces the cost
    # The negative sign means we move against the direction of the error
    w -= learning_rate * sum(weight_d) / len(weight_d)

# Test the network with unseen data
test_inputs = [5, 6]
test_targets = [10, 12]
pred = [predict(i) for i in test_inputs]

# Print test predictions vs targets
for i, t, p in zip(test_inputs, test_targets, pred):
    print(f"input:{i}, target:{t}, pred:{p:.4f}")
