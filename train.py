import numpy as np
from neural_network import NeuralNetwork
from data_loader import MNISTLoader

def train_neural_network():
    # 超参数
    input_size = 784    # 28x28像素
    hidden_size = 128   # 隐藏层神经元数量
    output_size = 10    # 0-9数字
    learning_rate = 0.1
    epochs = 10
    batch_size = 64
    
    # 加载数据
    loader = MNISTLoader()
    X_train, Y_train, X_test, Y_test = loader.load_data()
    
    # 创建神经网络
    nn = NeuralNetwork(input_size, hidden_size, output_size)
    
    print("开始训练神经网络...")
    print(f"网络结构: {input_size} -> {hidden_size} -> {output_size}")
    print(f"学习率: {learning_rate}, 批次大小: {batch_size}, 训练轮次: {epochs}")
    print("-" * 50)
    
    # 训练循环
    for epoch in range(epochs):
        total_loss = 0
        total_batches = 0
        
        # 使用小批量梯度下降
        for X_batch, Y_batch in loader.get_mini_batch(X_train, Y_train, batch_size):
            # 前向传播
            Y_hat = nn.forward(X_batch)
            
            # 计算损失
            loss = nn.compute_loss(Y_batch, Y_hat)
            total_loss += loss
            total_batches += 1
            
            # 反向传播
            nn.backward(X_batch, Y_batch, learning_rate)
        
        # 计算训练集准确率
        train_accuracy = nn.compute_accuracy(Y_train, nn.forward(X_train))
        
        # 计算测试集准确率
        test_accuracy = nn.compute_accuracy(Y_test, nn.forward(X_test))
        
        avg_loss = total_loss / total_batches
        print(f"Epoch {epoch + 1}/{epochs} - "
              f"Loss: {avg_loss:.4f} - "
              f"Train Acc: {train_accuracy:.4f} - "
              f"Test Acc: {test_accuracy:.4f}")
    
    # 保存模型
    nn.save_model('mnist_model.pkl')
    print("模型已保存为 'mnist_model.pkl'")
    
    # 最终测试
    final_accuracy = nn.compute_accuracy(Y_test, nn.forward(X_test))
    print(f"\n最终测试准确率: {final_accuracy:.4f}")

if __name__ == "__main__":
    train_neural_network()
