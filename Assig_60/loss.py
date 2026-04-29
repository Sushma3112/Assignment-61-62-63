"""
Write a Python program to calculate loss manually
Tasks:
1.Implement Mean Squared Error
2.Implement Binary Cross Entropy
3.Take actual and predicted values
4.Display the calculated loss
5.Explain which loss function is used for regression and classification
"""
import math
# ---------------------------------------------------------
# STEP 1 : Implement Mean Squared Error
# ---------------------------------------------------------


def Function_MSE(actual,predicted):
    n = len(actual)
    total_error = 0

    for i in range(n):
        error = actual[i] - predicted[i]
        total_error += error ** 2   # Squared error

    mse = total_error / n
    return mse


# Sample Data
actual = [10, 20, 30]
predicted = [12, 18, 33]

loss = Function_MSE(actual, predicted)
print("MSE Loss:", loss)

# ---------------------------------------------------------
# STEP 1 :Implement Binary Cross Entropy
# ---------------------------------------------------------

def Binary_CrossEntropy(actual, predicted):
    total_loss = 0
    n = len(actual)

    for i in range(n):
        y = actual[i]
        p = predicted[i]

        # Avoid log(0)
        p = max(min(p, 0.999), 0.001)

        loss = -(y * math.log(p) + (1 - y) * math.log(1 - p))
        total_loss += loss

    return total_loss / n


# Sample Data
actual = [1, 0, 1]
predicted = [0.9, 0.2, 0.8]

loss = Binary_CrossEntropy(actual, predicted)
print("Binary Cross Entropy Loss:", loss)
