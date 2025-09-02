import numpy as np
from neural_network import NeuralNetwork
from data_loader import MNISTLoader

def test_neural_network():
    # 加载数据
    loader = MNISTLoader()
    _, _, X_test, Y_test = loader.load_data()
    
    # 创建神经网络并加载模型
    nn = NeuralNetwork(784, 128, 10)
    nn.load_model('mnist_model.pkl')
    
    # 测试准确率
    Y_hat = nn.forward(X_test)
    accuracy = nn.compute_accuracy(Y_test, Y_hat)
    
    print(f"测试集准确率: {accuracy:.4f}")
    
    # 显示一些预测示例
    print("\n预测示例:")
    indices = np.random.choice(X_test.shape[1], 10, replace=False)
    for i, idx in enumerate(indices):
        image = X_test[:, idx].reshape(28, 28)
        true_label = np.argmax(Y_test[:, idx])
        prediction = nn.predict(X_test[:, idx:idx+1])[0]
        
        print(f"样本 {i+1}: 真实标签={true_label}, 预测={prediction}, "
              f"{'正确' if true_label == prediction else '错误'}")

def predict_single_image(nn, image_data):
    # 预测单个图像
    if image_data.shape != (784, 1):
        image_data = image_data.reshape(784, 1)
    
    prediction = nn.predict(image_data)[0]
    probabilities = nn.forward(image_data).flatten()
    
    print(f"预测结果: {prediction}")
    print("概率分布:")
    for i, prob in enumerate(probabilities):
        print(f"数字 {i}: {prob:.4f}")
    
    return prediction

if __name__ == "__main__":
    test_neural_network()
