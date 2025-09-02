import numpy as np
import urllib.request
import gzip
import os

class MNISTLoader:
    def __init__(self):
        self.base_url = 'http://yann.lecun.com/exdb/mnist/'
        self.files = {
            'train_images': 'train-images-idx3-ubyte.gz',
            'train_labels': 'train-labels-idx1-ubyte.gz',
            'test_images': 't10k-images-idx3-ubyte.gz',
            'test_labels': 't10k-labels-idx1-ubyte.gz'
        }
    
    def download_file(self, filename):
        # 下载文件
        if not os.path.exists(filename):
            print(f"下载 {filename}...")
            urllib.request.urlretrieve(self.base_url + filename, filename)
    
    def load_images(self, filename):
        # 加载图像数据
        self.download_file(filename)
        with gzip.open(filename, 'rb') as f:
            data = np.frombuffer(f.read(), np.uint8, offset=16)
        data = data.reshape(-1, 28 * 28).astype(np.float32)
        # 归一化到 [0, 1]
        data = data / 255.0
        return data.T  # 转置为 (特征数, 样本数)
    
    def load_labels(self, filename):
        # 加载标签数据
        self.download_file(filename)
        with gzip.open(filename, 'rb') as f:
            data = np.frombuffer(f.read(), np.uint8, offset=8)
        # 转换为one-hot编码
        one_hot = np.zeros((10, len(data)))
        for i, label in enumerate(data):
            one_hot[label, i] = 1
        return one_hot
    
    def load_data(self):
        # 加载所有数据
        print("加载MNIST数据集...")
        
        train_images = self.load_images(self.files['train_images'])
        train_labels = self.load_labels(self.files['train_labels'])
        test_images = self.load_images(self.files['test_images'])
        test_labels = self.load_labels(self.files['test_labels'])
        
        print(f"训练集: {train_images.shape[1]} 个样本")
        print(f"测试集: {test_images.shape[1]} 个样本")
        
        return train_images, train_labels, test_images, test_labels
    
    def get_mini_batch(self, X, Y, batch_size):
        # 获取小批量数据
        m = X.shape[1]
        indices = np.random.permutation(m)
        for i in range(0, m, batch_size):
            batch_indices = indices[i:i + batch_size]
            yield X[:, batch_indices], Y[:, batch_indices]
