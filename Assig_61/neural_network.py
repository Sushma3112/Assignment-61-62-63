"""
1 : Create a neural network model to predict whether a customer will leave a service.
Features:
1.	Age
2.	Monthly charges
3.	Tenure
4.	Number of complaints
5.	Customer support calls

X = [
[25, 500, 12, 1, 2],
[30, 700, 24, 0, 1],
[45, 1200, 6, 5, 8],
[50, 1500, 5, 6, 10],
[28, 600, 18, 1, 1],
[35, 800, 30, 0, 0],
[48, 1400, 4, 7, 9],
[52, 1600, 3, 8, 12],
[27, 550, 20, 0, 1],
[42, 1300, 8, 4, 7]
]

y = [
0, 0, 1, 1, 0,
0, 1, 1, 0, 1
]

Output:


0 = Customer will stay
1 = Customer will leave

Tasks:
1.	Load or create dataset.
2.	Clean the dataset.
3.	Apply StandardScaler.
4.	Train FNN model.
5.	Evaluate accuracy.

Feature Meaning
[Age, Monthly Charges, Tenure, Complaints, Support Calls]

Output Meaning
 
0 = Customer will stay
1 = Customer will leave

Test Input
new_customer = [[46, 1450, 5, 6, 9]]

Expected Output
Prediction: Customer may leave


"""

# Import required libraries
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report

# ------------------------------------------------------------
# Step 1: Load or create dataset.
# Each row contains:
# [Age, Monthly Charges, Tenure, Complaints, Support Calls]
# Output:
# 0 = Customer will stay
#1 = Customer will leave
# ------------------------------------------------------------

X = [
    [25, 500, 12, 1, 2],
    [30, 700, 24, 0, 1],
    [45, 1200, 6, 5, 8],
    [50, 1500, 5, 6, 10],
    [28, 600, 18, 1, 1],
    [35, 800, 30, 0, 0],
    [48, 1400, 4, 7, 9],
    [52, 1600, 3, 8, 12],
    [27, 550, 20, 0, 1],
    [42, 1300, 8, 4, 7]
    ]

y = [0, 0, 1, 1, 0,0, 1, 1, 0, 1]

# ------------------------------------------------------------
# Step 2: Split dataset into training and testing data
# Training data is used to teach the model
# Testing data is used to check performance
# ------------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# ------------------------------------------------------------
# Step 3: Create the Feedforward Neural Network model
# hidden_layer_sizes=(5,) means 1 hidden layer with 5 neurons
# activation='relu' is used in hidden layer
# max_iter=1000 means training runs up to 1000 times if needed
# ------------------------------------------------------------

model = MLPClassifier(
    hidden_layer_sizes=(5,),
    activation='relu',
    solver='adam',
    max_iter=1000,    #ephocs 
    random_state=42
)

# ------------------------------------------------------------
# Step 4: Train the model
# The model learns patterns from training data
# ------------------------------------------------------------

model.fit(X_train, y_train)

# ------------------------------------------------------------
# Step 5: Predict using test data
# ------------------------------------------------------------

y_pred = model.predict(X_test)

# ------------------------------------------------------------
# Step 6: Check model accuracy
# ------------------------------------------------------------

print("Actual Output   :", y_test)
print("Predicted Output:", y_pred.tolist())

accuracy = accuracy_score(y_test, y_pred)
print("\nAccuracy of model:", accuracy)

# Detailed report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# ------------------------------------------------------------
# Step 7: Test with new customer data
# Example:
# Age=46
#  Monthly Charges =1450
# Tenure=5
# Complaints=6
# Support Calls = 9
#    
# ------------------------------------------------------------

new_customer = [[46,1450,5,6,9]]
prediction = model.predict(new_customer)

if prediction[0] == 1:
    print("\nCustomer will stay")
else:
    print("\nCustomer will leave")