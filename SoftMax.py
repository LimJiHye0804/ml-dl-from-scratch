import numpy as np

class SoftMax():
    def __init__(self, learning_rate, n_iters):
        self.lr = learning_rate
        self.n_iters = n_iters
        
    def _softmax(self, z):
        """
        Compute the softmax function
        """
        max_z = np.max(z, axis=1, keepdims=True)
        exp_z = np.exp(z - max_z)  # for numerical stability
        sum_exp_z = np.sum(exp_z, axis=1, keepdims=True)
        p = exp_z / sum_exp_z
        return p
    def one_hot(self, y, n_classes):
        """
        Convert class labels to one-hot encoding
        """
    def _forward(self, x):
        """
        Compute z, y_hat
        """
        # z = wx + b
        # y_hat = self.sigmoid(z)
        z = np.dot(x, self.weights) + self.bias
        y_hat = self._softmax(z)
        return z, y_hat
    
    def _compute_loss(self, y, y_hat):
        """
        Compute the logistic loss
        First now on binary classification loss
        """
        # y is 0 or 1 
        # y_hat is between 0 and 1
        y_hat = np.clip(y_hat, 1e-15, 1 - 1e-15)
        n = len(y)
        # then y is np? or list?
        loss = - (1/n) * np.sum(y * np.log(y_hat) + (1 -y) * np.log(1 - y_hat))
        return loss

    
    def _compute_gradient(self, X, y, y_hat):
        """
        Compute the gradients for weights and bias
        """
        n = len(y)
        dw = (1/n) * X.T.dot(y_hat - y) #result of differentiate loss wrt w
        db = (1/n) * np.sum(y_hat - y) #result of differentiate loss wrt b
        return dw, db

    def fit(self, X, y):
        """
        Fit the model to the data
        """
        X = np.array(X)
        y = np.array(y)

        # reshape y if needed
        if y.ndim ==2 and y.shape[1] ==1:
            y = y.flatten()
        elif y.ndim ==2 and y.shape[1] != 1:
            raise ValueError("y should be a 1D array or a 2D array with one column")
        n_samples, n_features = X.shape

        # confirm y contains only 0 and 1
        unique_values = np.unique(y)
        if not np.array_equal(unique_values, [0, 1]):
            raise ValueError("change y label to 0 and 1")

        # initialize w & b
        self.weights = np.zeros(n_features)
        self.bias = 0.0

        # update w & b
        for _ in range(self.n_iters):
            z, y_hat = self._forward(X)
            loss = self._compute_loss(y, y_hat)
            dw, db = self._compute_gradient(X, y, y_hat)
            self.weights -= self.lr * dw
            self.bias -= self.lr * db

            if (_ % 50 == 0):
                print(f"Loss at iter {_}: {loss}")
            
    def predict_proba(self, X):
        """
        Predict probability estimates for input data X
        """
        X = np.array(X)
        _,y_hat = self._forward(X)
        return y_hat

    def predict(self, X, th = 0.5):
        """
        Predict class labels for input data X
        """
        X = np.array(X)
        y_hat = self.predict_proba(X)
        y_pred = [1 if i > th else 0 for i in y_hat]
        return np.array(y_pred)
