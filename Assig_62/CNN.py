"""
1: Write a Python program to manually perform convolution.
Input:
A 5x5 matrix representing grayscale image.
Kernel:
A 3x3 edge detection filter.
Tasks:
1.	Move kernel over image.
2.	Perform multiplication and addition.
3.	Generate feature map.
4.	Print each region calculation.

Input Image Matrix

image =	[	
[0,	0,	0,	0,	0],
[0,	0,	0,	0,	0],
[1,	1,	1,	1,	1],
[0,	0,	0,	0,	0],
[0,	0,	0,	0,	0]
]

Kernel Matrix

kernel =	[	
[-1,	-1,	-1],
[ 0,	0,	0],
[ 1,	1,	1]
]

First Region Calculation
Region:
0 0 0
0 0 0
1 1 1

Kernel:
-1	-1	-1
0	0	0
1	1	1
 
Calculation:
0*-1 + 0*-1 + 0*-1 +
0*0	+ 0*0	+ 0*0	+
1*1	+ 1*1	+ 1*1

Output = 3

Expected Feature Map
feature_map = [ [3, 3, 3],
[0, 0, 0],
[-3, -3, -3]
]




"""


import numpy as np
import matplotlib.pyplot as plt
import time

# ------------------------------------------------------------
# Function to display matrix
# ------------------------------------------------------------
def Marvellous_Display(matrix, title):
    plt.figure(figsize=(4, 4))
    plt.imshow(matrix, cmap='gray', interpolation='nearest')
    plt.title(title)
    plt.colorbar()

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            plt.text(j, i, f"{matrix[i][j]:.1f}",
                     ha='center', va='center',
                     color='red', fontsize=12)

    plt.show()

# ------------------------------------------------------------
# Function to display highlighted region animation
# ------------------------------------------------------------
def Marvellous_ShowConvolutionStep(image, kernel, start_row, start_col, current_output=None, step_title=""):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    # ---------------- Image with highlighted region ----------------
    axes[0].imshow(image, cmap='gray', interpolation='nearest')
    axes[0].set_title("Input Image")
    
    for i in range(image.shape[0]):
        for j in range(image.shape[1]):
            color = 'red'
            axes[0].text(j, i, f"{int(image[i][j])}", ha='center', va='center', color=color, fontsize=12)

    # Draw rectangle for active region
    rect_x = start_col - 0.5
    rect_y = start_row - 0.5
    rectangle = plt.Rectangle((rect_x, rect_y), 3, 3, fill=False, edgecolor='yellow', linewidth=3)
    axes[0].add_patch(rectangle)

    # ---------------- Kernel ----------------
    axes[1].imshow(kernel, cmap='gray', interpolation='nearest')
    axes[1].set_title("Kernel")
    for i in range(kernel.shape[0]):
        for j in range(kernel.shape[1]):
            axes[1].text(j, i, f"{int(kernel[i][j])}", ha='center', va='center', color='red', fontsize=12)

    # ---------------- Output Map ----------------
    if current_output is None:
        current_output = np.zeros((3, 3))

    axes[2].imshow(current_output, cmap='gray', interpolation='nearest')
    axes[2].set_title(step_title)
    for i in range(current_output.shape[0]):
        for j in range(current_output.shape[1]):
            axes[2].text(j, i, f"{current_output[i][j]:.1f}", ha='center', va='center', color='red', fontsize=12)

    plt.tight_layout()
    plt.show()

# ------------------------------------------------------------
# Function for Convolution with animation
# ------------------------------------------------------------
def Marvellous_Convolution_Animated(image, kernel, delay=1.5):

    rows, cols = image.shape
    krows, kcols = kernel.shape

    output_rows = rows - krows + 1
    output_cols = cols - kcols + 1

    output = np.zeros((output_rows, output_cols))

    print("\n" + "-" * 60)
    print("STEP 1 : CONVOLUTION LAYER")
    print("-" * 60)

    for i in range(output_rows):
        for j in range(output_cols):
            region = image[i:i+krows, j:j+kcols]
            multiplication = region * kernel
            result = np.sum(multiplication)
            output[i][j] = result

            print(f"\nConvolution Region Position -> Row:{i}, Col:{j}")
            print("\nSelected Region:")
            print(region)
            print("\nKernel:")
            print(kernel)
            print("\nRegion * Kernel:")
            print(multiplication)
            print("\nSum =", result)

            Marvellous_ShowConvolutionStep(
                image,
                kernel,
                i,
                j,
                output,
                step_title=f"Feature Map Building (Row {i}, Col {j})"
            )
            time.sleep(delay)

    print("\nFinal Convolution Output:")
    print(output)

    return output



# ------------------------------------------------------------
# Main Function
# ------------------------------------------------------------
def Marvellous_CNN_Animated():

    print("Choose Input Image")
    print("1 : Vertical Line")
    print("2 : Horizontal Line")

    choice = int(input("Enter your choice : "))

    if choice == 1:
        image = np.array([	
    [0,	0,	0,	0,	0],
    [0,	0,	0,	0,	0],
    [1,	1,	1,	1,	1],
    [0,	0,	0,	0,	0],
    [0,	0,	0,	0,	0]
    ], dtype=float)
        actual = "Vertical Line"
    else:
        image = np.array([
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0],
            [1, 1, 1, 1, 1],
            [0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0]
        ], dtype=float)
        actual = "Horizontal Line"

    print("\n" + "-" * 60)
    print("INPUT IMAGE")
    print("-" * 60)
    print("\nActual Input =", actual)
    print(image)
    Marvellous_Display(image, "Input Image")

    kernel = np.array([
        [-1,  -1, -1],
        [0,  0, -0],
        [1,  1, 1]
    ], dtype=float)

    print("\n" + "-" * 60)
    print("KERNEL")
    print("-" * 60)
    print("\nKernel for Vertical Line Detection:")
    print(kernel)
    Marvellous_Display(kernel, "Kernel")

    conv = Marvellous_Convolution_Animated(image, kernel, delay=1.0)
    Marvellous_Display(conv, "Final Convolution Output")

   
  
if __name__ == "__main__" :
    Marvellous_CNN_Animated()
