import numpy as np
import pickle
import gzip
import os

class NeuralNetwork:
    def __init__(self, input_size, hidden_size, output_size):
        # 初始化权重和偏置
        self.W1 = np.random.randn(hidden_size, input_size) * 0.01
        self.b1 = np.zeros((hidden_size, 1))
        self.W2 = np.random.randn(output_size, hidden_size) * 0.01
        self.b2 = np.zeros((output_size, 1))
        
    def sigmoid(self, x):
        # Sigmoid激活函数
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))  # 防止溢出
    
    def sigmoid_derivative(self, x):
        # Sigmoid导数
        return x * (1 - x)
    
    def softmax(self, x):
        # Softmax函数
        exp_x = np.exp(x - np.max(x, axis=0, keepdims=True))  # 防止溢出
        return exp_x / np.sum(exp_x, axis=0, keepdims=True)
    
    def forward(self, X):
        # 前向传播
        self.Z1 = np.dot(self.W1, X) + self.b1
        self.A1 = self.sigmoid(self.Z1)
        self.Z2 = np.dot(self.W2, self.A1) + self.b2
        self.A2 = self.softmax(self.Z2)
        return self.A2
    
    def backward(self, X, Y, learning_rate):
        # 反向传播
        m = X.shape[1]
        
        # 计算输出层误差
        dZ2 = self.A2 - Y
        dW2 = np.dot(dZ2, self.A1.T) / m
        db2 = np.sum(dZ2, axis=1, keepdims=True) / m
        
        # 计算隐藏层误差
        dZ1 = np.dot(self.W2.T, dZ2) * self.sigmoid_derivative(self.A1)
        dW1 = np.dot(dZ1, X.T) / m
        db1 = np.sum(dZ1, axis=1, keepdims=True) / m
        
        # 更新权重和偏置
        self.W2 -= learning_rate * dW2
        self.b2 -= learning_rate * db2
        self.W1 -= learning_rate * dW1
        self.b1 -= learning_rate * db1
    
    def compute_loss(self, Y, Y_hat):
        # 计算交叉熵损失
        m = Y.shape[1]
        log_probs = -np.log(Y_hat[Y.argmax(axis=0), np.arange(m)])
        loss = np.sum(log_probs) / m
        return loss
    
    def compute_accuracy(self, Y, Y_hat):
        # 计算准确率
        predictions = np.argmax(Y_hat, axis=0)
        labels = np.argmax(Y, axis=0)
        accuracy = np.mean(predictions == labels)
        return accuracy
    
    def predict(self, X):
        # 预测
        A2 = self.forward(X)
        return np.argmax(A2, axis=0)
    
    def save_model(self, filename):
        # 保存模型
        model_data = {
            'W1': self.W1,
            'b1': self.b1,
            'W2': self.W2,
            'b2': self.b2
        }
        with open(filename, 'wb') as f:
            pickle.dump(model_data, f)
    
    def load_model(self, filename):
        # 加载模型
        with open(filename, 'rb') as f:
            model_data = pickle.load(f)
        self.W1 = model_data['W1']
        self.b1 = model_data['b1']
        self.W2 = model_data['W2']
        self.b2 = model_data['b2']
