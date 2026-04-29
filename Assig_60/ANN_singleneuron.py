"""
1.Write a python program to simulate a single artificial neuron 
Input:
X1=2
X2 =3
w1=0.4
w2 = 0.6
bias = 0.5
Tasks
1.Calculate weighted sum
2. Apply sigmoid actiovation function
3.Display final output
4.Explain wether output is close to 0 or 1

"""
import math
import numpy as np 



# ---------------------------------------------------------
# STEP 1 : Sigmoid Activation Function
# ---------------------------------------------------------
# Sigmoid converts input into range (0, 1)
# Used for probability-based outputs

def sigmoid(z):
    """
    Sigmoid Function
    Formula: 1 / (1 + e^(-z))
    """
    return 1 / (1 + math.exp(-z))

# ---------------------------------------------------------
# STEP 2 : Neuron Forward Pass
# ---------------------------------------------------------
# Performs:
# 1. Weighted sum
# 2. Add bias
# 3. Apply sigmoid activation

def neuron_forward(inputs, weights, bias):

    print("\n----- NEURON CALCULATION START -----\n")

    # Display inputs
    print("Inputs (x)   :", inputs)
    print("Weights (w)  :", weights)
    print("Bias (b)     :", bias)

    # -----------------------------------------------------
    # Weighted Sum Calculation
    # z = w·x + b
    # -----------------------------------------------------

    z = sum(w * x for w, x in zip(weights, inputs)) + bias

    print("\nStep 1 : Weighted Sum")
    print("z =", z)

    # -----------------------------------------------------
    # Apply Sigmoid Activation
    # -----------------------------------------------------

    y_hat = sigmoid(z)

    print("\nStep 2 : Activation Function")
    print("Activation Function : Sigmoid")
    print("Output (ŷ) =", y_hat)

    print("\n----- NEURON CALCULATION END -----\n")

    return z, y_hat


def main():

    print("\n========= SIGMOID NEURON =========\n")

    # Example inputs
    inputs = [ 2.0, 3.0]

    # Weights
    weights = [0.4, 0.6]

    # Bias
    bias = 0.5

    # Forward pass
    z, y_hat = neuron_forward(inputs, weights, bias)

    print("Final z     :", z)
    print("Final y_hat :", y_hat)

   

if __name__ == "__main__":
    main()



