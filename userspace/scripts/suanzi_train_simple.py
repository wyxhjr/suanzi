#!/usr/bin/env python3
"""
Suanzi 简化训练脚本 (使用 NumPy)
训练 QoS 分类器 - 用于演示流程
"""

import os
import sys
import argparse
import numpy as np
import json
from pathlib import Path

class Colors:
    GREEN = '\033[92m'
    RED = '\033[91m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    END = '\033[0m'

class SimpleMLPClassifier:
    """
    简化的 MLP 分类器 (NumPy 实现)
    Architecture: 4 -> 16 -> 2
    """
    
    def __init__(self, input_dim=4, hidden_dim=16, output_dim=2):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        
        # 初始化权重 (Xavier initialization)
        self.W1 = np.random.randn(input_dim, hidden_dim) * np.sqrt(2.0 / input_dim)
        self.b1 = np.zeros(hidden_dim)
        self.W2 = np.random.randn(hidden_dim, output_dim) * np.sqrt(2.0 / hidden_dim)
        self.b2 = np.zeros(output_dim)
        
    def relu(self, x):
        return np.maximum(0, x)
        
    def relu_derivative(self, x):
        return (x > 0).astype(float)
        
    def softmax(self, x):
        exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)
        
    def forward(self, X):
        """前向传播"""
        self.z1 = X @ self.W1 + self.b1
        self.a1 = self.relu(self.z1)
        self.z2 = self.a1 @ self.W2 + self.b2
        self.a2 = self.softmax(self.z2)
        return self.a2
        
    def backward(self, X, y, learning_rate=0.001):
        """反向传播"""
        m = X.shape[0]
        
        # 输出层梯度
        dz2 = self.a2.copy()
        dz2[range(m), y] -= 1
        dz2 /= m
        
        dW2 = self.a1.T @ dz2
        db2 = np.sum(dz2, axis=0)
        
        # 隐藏层梯度
        da1 = dz2 @ self.W2.T
        dz1 = da1 * self.relu_derivative(self.z1)
        
        dW1 = X.T @ dz1
        db1 = np.sum(dz1, axis=0)
        
        # 更新权重
        self.W1 -= learning_rate * dW1
        self.b1 -= learning_rate * db1
        self.W2 -= learning_rate * dW2
        self.b2 -= learning_rate * db2
        
    def predict(self, X):
        """预测"""
        probs = self.forward(X)
        return np.argmax(probs, axis=1)
        
    def get_weights(self):
        """获取权重"""
        return {
            'W1': self.W1,
            'b1': self.b1,
            'W2': self.W2,
            'b2': self.b2
        }

class SuanziTrainer:
    """Suanzi 训练器"""
    
    def __init__(self, data_file, output_dir="./models"):
        self.data_file = Path(data_file)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"{Colors.BLUE}Suanzi 简化训练器 (NumPy){Colors.END}")
        print(f"数据文件: {self.data_file}")
        print(f"输出目录: {self.output_dir}")
        print()
        
    def load_data(self):
        """加载数据"""
        print(f"{Colors.BLUE}加载数据...{Colors.END}")
        
        if not self.data_file.exists():
            print(f"{Colors.RED}错误: 数据文件不存在: {self.data_file}{Colors.END}")
            return False
            
        data = np.load(self.data_file)
        features = data['features']
        labels = data['labels']
        
        print(f"  样本数: {len(features)}")
        print(f"  特征维度: {features.shape[1]}")
        print(f"  类别数: {len(np.unique(labels))}")
        
        # 归一化特征
        self.feature_mean = features.mean(axis=0)
        self.feature_std = features.std(axis=0) + 1e-8
        features = (features - self.feature_mean) / self.feature_std
        
        # 划分训练集和测试集
        n_train = int(0.8 * len(features))
        indices = np.random.permutation(len(features))
        
        self.X_train = features[indices[:n_train]]
        self.y_train = labels[indices[:n_train]]
        self.X_test = features[indices[n_train:]]
        self.y_test = labels[indices[n_train:]]
        
        print(f"  训练集: {len(self.X_train)}")
        print(f"  测试集: {len(self.X_test)}")
        print(f"{Colors.GREEN}✓ 数据加载完成{Colors.END}\n")
        
        return True
        
    def train(self, epochs=100, batch_size=64, lr=0.01):
        """训练模型"""
        print(f"{Colors.BLUE}开始训练...{Colors.END}")
        print(f"  Epochs: {epochs}")
        print(f"  Batch size: {batch_size}")
        print(f"  Learning rate: {lr}")
        print()
        
        # 创建模型
        self.model = SimpleMLPClassifier(
            input_dim=4,
            hidden_dim=16,
            output_dim=2
        )
        
        # 训练循环
        best_acc = 0.0
        n_batches = len(self.X_train) // batch_size
        
        for epoch in range(epochs):
            # 打乱训练数据
            indices = np.random.permutation(len(self.X_train))
            X_shuffled = self.X_train[indices]
            y_shuffled = self.y_train[indices]
            
            # Mini-batch 训练
            for i in range(n_batches):
                start = i * batch_size
                end = start + batch_size
                X_batch = X_shuffled[start:end]
                y_batch = y_shuffled[start:end]
                
                # 前向和反向传播
                self.model.forward(X_batch)
                self.model.backward(X_batch, y_batch, lr)
            
            # 评估
            if (epoch + 1) % 10 == 0 or epoch == 0:
                train_pred = self.model.predict(self.X_train)
                train_acc = np.mean(train_pred == self.y_train) * 100
                
                test_pred = self.model.predict(self.X_test)
                test_acc = np.mean(test_pred == self.y_test) * 100
                
                print(f"Epoch [{epoch+1}/{epochs}] "
                      f"Train Acc: {train_acc:.2f}% | Test Acc: {test_acc:.2f}%")
                
                if test_acc > best_acc:
                    best_acc = test_acc
                    self.best_weights = self.model.get_weights()
        
        print(f"\n{Colors.GREEN}✓ 训练完成{Colors.END}")
        print(f"  最佳测试准确率: {best_acc:.2f}%")
        
        # 加载最佳权重
        self.model.W1 = self.best_weights['W1']
        self.model.b1 = self.best_weights['b1']
        self.model.W2 = self.best_weights['W2']
        self.model.b2 = self.best_weights['b2']
        
        return True
        
    def save_model(self, filename="qos_classifier_simple.npz"):
        """保存模型"""
        output_file = self.output_dir / filename
        
        np.savez(
            output_file,
            W1=self.model.W1,
            b1=self.model.b1,
            W2=self.model.W2,
            b2=self.model.b2,
            feature_mean=self.feature_mean,
            feature_std=self.feature_std,
            model_config={
                'input_dim': 4,
                'hidden_dim': 16,
                'output_dim': 2
            }
        )
        
        print(f"{Colors.GREEN}✓ 模型已保存: {output_file}{Colors.END}")
        
        # 同时保存为 JSON 格式 (便于查看)
        json_file = self.output_dir / filename.replace('.npz', '.json')
        model_dict = {
            'W1': self.model.W1.tolist(),
            'b1': self.model.b1.tolist(),
            'W2': self.model.W2.tolist(),
            'b2': self.model.b2.tolist(),
            'feature_mean': self.feature_mean.tolist(),
            'feature_std': self.feature_std.tolist(),
            'model_config': {
                'input_dim': 4,
                'hidden_dim': 16,
                'output_dim': 2
            }
        }
        
        with open(json_file, 'w') as f:
            json.dump(model_dict, f, indent=2)
        
        print(f"{Colors.GREEN}✓ JSON 模型已保存: {json_file}{Colors.END}")
        
        return True
        
    def print_model_info(self):
        """打印模型信息"""
        print(f"\n{Colors.BLUE}模型信息:{Colors.END}")
        print(f"  架构: 4 -> 16 -> 2")
        
        total_params = (
            self.model.W1.size + self.model.b1.size +
            self.model.W2.size + self.model.b2.size
        )
        
        print(f"  总参数数: {total_params}")
        print(f"  权重形状:")
        print(f"    W1: {self.model.W1.shape}")
        print(f"    b1: {self.model.b1.shape}")
        print(f"    W2: {self.model.W2.shape}")
        print(f"    b2: {self.model.b2.shape}")

def main():
    parser = argparse.ArgumentParser(description='Suanzi 简化训练脚本')
    parser.add_argument('-d', '--data', required=True,
                       help='训练数据文件 (.npz)')
    parser.add_argument('-o', '--output', default='./models',
                       help='输出目录 (默认: ./models)')
    parser.add_argument('-e', '--epochs', type=int, default=100,
                       help='训练轮数 (默认: 100)')
    parser.add_argument('-b', '--batch-size', type=int, default=64,
                       help='批大小 (默认: 64)')
    parser.add_argument('-lr', '--learning-rate', type=float, default=0.01,
                       help='学习率 (默认: 0.01)')
    
    args = parser.parse_args()
    
    np.random.seed(42)
    
    trainer = SuanziTrainer(
        data_file=args.data,
        output_dir=args.output
    )
    
    # 加载数据
    if not trainer.load_data():
        return 1
    
    # 训练模型
    if not trainer.train(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.learning_rate
    ):
        return 1
    
    # 打印模型信息
    trainer.print_model_info()
    
    # 保存模型
    if not trainer.save_model():
        return 1
    
    print(f"\n{Colors.GREEN}✓ 训练流程完成！{Colors.END}")
    return 0

if __name__ == '__main__':
    sys.exit(main())
