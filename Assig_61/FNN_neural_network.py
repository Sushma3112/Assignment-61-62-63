"""

2 : Create a neural network model to predict loan approval.
Features:
1.	Applicant income
2.	Credit score
3.	Loan amount
4.	Existing EMI
5.	Employment status

Output:

0 = Loan rejected
1 = Loan approved

Tasks:
1.	Preprocess categorical values.
2.	Apply scaling.
3.	Train FNN model.
4.	Evaluate model.
5.	Predict approval for new applicant.

Dataset
X = [
[25000, 600, 200000, 10000, 0],
[40000, 700, 300000, 8000, 1],
[60000,	750,	500000,	12000,	1],
[20000,	550,	150000,	15000,	0],
[80000,	800,	700000,	10000,	1],
[35000,	650,	250000,	9000, 1],
	[18000,	500,	100000,	12000,	0],
	[90000,	850,	800000,	15000,	1],
	[30000,	580,	200000,	14000,	0],
	[70000,	780,	600000,	10000,	1]
]					
 
y = [
0, 1, 1, 0, 1,
1, 0, 1, 0, 1
]

Feature Meaning
[Income, Credit Score, Loan Amount, Existing EMI, Employment Status] Employment Status:
0 = Not Stable
1 = Stable

Test Input
new_applicant = [[55000, 720, 400000, 10000, 1]]

Expected Output
Prediction: Loan Approved

"""
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score,classification_report

# ------------------------------------------------------------
# Step 1: Load or create dataset.
# Each row contains:
# [Income, Credit Score, Loan Amount, Existing EMI, Employment Status] Employment Status:
# Output:
#0 = Not Stable
#1 = Stable
# ------------------------------------------------------------

X = [
[25000, 600, 200000, 10000, 0],
[40000, 700, 300000, 8000, 1],
[60000,	750,500000,	12000,	1],
[20000,	550,	150000,	15000,	0],
[80000,	800,	700000,	10000,	1],
[35000,	650,	250000,	9000, 1],
	[18000,	500,	100000,	12000,	0],
	[90000,	850,	800000,	15000,	1],
	[30000,	580,	200000,	14000,	0],
	[70000,	780,	600000,	10000,	1]
]					
y = [0, 1, 1, 0, 1, 1, 0, 1, 0, 1]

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
#Income = 55000
# Credit Score = 720
#  Loan Amount =400000
# Existing EMI =10000      
#Employment Status =1  
#    
# ------------------------------------------------------------

new_applicant = [[55000, 720, 400000, 10000, 1]]
prediction = model.predict(new_applicant)

if prediction[0] == 1:
    print("\nLoan rejected")
else:
    print("\nLoan approved")  