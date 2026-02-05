# Linear Regression From Scratch

A machine learning project that implements **Linear Regression using pure NumPy**, including manual **Backpropagation (Gradient Descent)** without using any machine learning libraries.

Built using Python numerical computing and visualization tools.

---

## Features

- Linear regression built completely from scratch  
- Manual backpropagation and gradient descent  
- Train and test data split  
- Loss tracking per epoch  
- Visualization of predictions and loss curves  
- No ML frameworks used  

---

## Model Details

- Model Type: Single-variable Linear Regression  
- Loss Function: Mean Squared Error (MSE)  
- Optimization Method: Gradient Descent  
- Training Approach: Manual Backpropagation  
- Dataset: Synthetic linear data  

---

## Backpropagation

Backpropagation is the process of sending the prediction error backward through the model to compute how much each parameter contributed to the error.

### Training Steps Per Epoch

1. **Forward Pass**
```
y_pred = weight * X + bias
```

2. **Compute Loss**
```
Loss = mean((y_true - y_pred)^2)
```

3. **Compute Gradients**
```
dW = (-2/n) * Σ(X * (y_true - y_pred))
db = (-2/n) * Σ(y_true - y_pred)
```

4. **Update Parameters**
```
weight = weight - learning_rate * dW
bias   = bias   - learning_rate * db
```

This repeated backward flow of error to update parameters is called **Backpropagation**.

---

## Tech Stack

- Python  
- NumPy  
- Matplotlib  

---

## Run Locally

### 1. Clone the repository
```
git clone https://github.com/pratyoos/linear-regression-scratch.git  
cd linear-regression-scratch
```

### 2. Install dependencies
```
pip install -r requirements.txt
```

### 3. Run the notebook
```
jupyter notebook main.ipynb
```

---

## Project Structure

```
.
├── .gitignore           # Git ignore file
├── main.ipynb           # Linear regression training script
├── README.md            # Project documentation
└── requirements.txt     # Python dependencies
```

---

## Output

- Scatter plot of training vs testing data  
- Prediction line showing model fit  
- Loss curve showing training and testing loss over epochs  
- Final learned weight and bias printed in console

---

## Author
Made with ❤️ by [Pratyoos](https://github.com/pratyoos)