"""
3: Write a Python program to show flattening.
Tasks:
1.	Take a 2D matrix.
2.	Convert it into a 1D vector.
3.	Pass it to a fully connected layer.
4.	Calculate final output manually.
5.	Explain the role of flatten layer in CNN.

Input Matrix
matrix = [
[6, 4],
[8, 6]
]

Expected Flatten Output
flatten_output = [6, 4, 8, 6]

"""
import numpy as np
import matplotlib.pyplot as plt
import time
import tensorflow as tf

print("----- Marvellous TensorFlow Tensor Creation Example -----")

# ------------------------------------------------------------
# Function to print line
# ------------------------------------------------------------
def Marvellous_Line():
    print("\n" + "-" * 60)

# ------------------------------------------------------------
# Scalar tensor (single value)
scalar_tensor = tf.constant(10)# single value empty tuple display
print("Scalar Tensor:")
print(scalar_tensor)
print()



# 2D tensor (matrix)
matrix_tensor = tf.constant([
    [6, 4],
    [8, 6]

])
print("2D Tensor / Matrix:")
print(matrix_tensor)
print()

#Convert it into a 1D vector.
flatten_output = tf.reshape(matrix_tensor, [-1])

print("\nFlatten Output:")
print(flatten_output)

weights = np.array([0.5, 0.2, 0.1, 0.7])
bias = 1

print("\nWeights:", weights)
print("Bias:", bias)


multiplication = flatten_output * weights

print("\nInput × Weight:")
for i in range(len(flatten_output)):
    print(f"{flatten_output[i]} × {weights[i]} = {multiplication[i]:.2f}")

# Sum
total = np.sum(multiplication)
print("\nSum =", total)

# 4 Calculate final output manually.
final_output = total + bias
print("Final Output =", final_output)