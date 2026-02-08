#!/usr/bin/env python3
"""
Suanzi 模型训练脚本
训练 QoS 分类器 (2-layer MLP)
"""

import os
import sys
import argparse
import numpy as np
from pathlib import Path

# 尝试导入 PyTorch
try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import Dataset, DataLoader
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    print("Error: PyTorch not available")
    print("Please install: pip install torch")
    sys.exit(1)

class Colors:
    GREEN = '\033[92m'
    RED = '\033[91m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    END = '\033[0m'

class QoSDataset(Dataset):
    """QoS 数据集"""
    
    def __init__(self, features, labels):
        self.features = torch.FloatTensor(features)
        self.labels = torch.LongTensor(labels)
        
    def __len__(self):
        return len(self.labels)
        
    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]

class QoSClassifier(nn.Module):
    """
    QoS 分类器 - 2-layer MLP
    Architecture: 4 -> 16 -> 2
    """
    
    def __init__(self, input_dim=4, hidden_dim=16, output_dim=2):
        super(QoSClassifier, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        
    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x

class SuanziTrainer:
    """Suanzi 训练器"""
    
    def __init__(self, data_file, output_dir="./models", device="cpu"):
        self.data_file = Path(data_file)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.device = torch.device(device)
        
        print(f"{Colors.BLUE}Suanzi 模型训练器{Colors.END}")
        print(f"数据文件: {self.data_file}")
        print(f"输出目录: {self.output_dir}")
        print(f"设备: {self.device}")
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
        train_idx = indices[:n_train]
        test_idx = indices[n_train:]
        
        self.train_dataset = QoSDataset(features[train_idx], labels[train_idx])
        self.test_dataset = QoSDataset(features[test_idx], labels[test_idx])
        
        print(f"  训练集: {len(self.train_dataset)}")
        print(f"  测试集: {len(self.test_dataset)}")
        print(f"{Colors.GREEN}✓ 数据加载完成{Colors.END}\n")
        
        return True
        
    def train(self, epochs=50, batch_size=64, lr=0.001):
        """训练模型"""
        print(f"{Colors.BLUE}开始训练...{Colors.END}")
        print(f"  Epochs: {epochs}")
        print(f"  Batch size: {batch_size}")
        print(f"  Learning rate: {lr}")
        print()
        
        # 创建数据加载器
        train_loader = DataLoader(
            self.train_dataset,
            batch_size=batch_size,
            shuffle=True
        )
        test_loader = DataLoader(
            self.test_dataset,
            batch_size=batch_size,
            shuffle=False
        )
        
        # 创建模型
        self.model = QoSClassifier(
            input_dim=4,
            hidden_dim=16,
            output_dim=2
        ).to(self.device)
        
        # 损失函数和优化器
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        
        # 训练循环
        best_acc = 0.0
        for epoch in range(epochs):
            # 训练阶段
            self.model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0
            
            for features, labels in train_loader:
                features = features.to(self.device)
                labels = labels.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(features)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                _, predicted = outputs.max(1)
                train_total += labels.size(0)
                train_correct += predicted.eq(labels).sum().item()
            
            train_loss /= len(train_loader)
            train_acc = 100.0 * train_correct / train_total
            
            # 测试阶段
            self.model.eval()
            test_loss = 0.0
            test_correct = 0
            test_total = 0
            
            with torch.no_grad():
                for features, labels in test_loader:
                    features = features.to(self.device)
                    labels = labels.to(self.device)
                    
                    outputs = self.model(features)
                    loss = criterion(outputs, labels)
                    
                    test_loss += loss.item()
                    _, predicted = outputs.max(1)
                    test_total += labels.size(0)
                    test_correct += predicted.eq(labels).sum().item()
            
            test_loss /= len(test_loader)
            test_acc = 100.0 * test_correct / test_total
            
            # 打印进度
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f"Epoch [{epoch+1}/{epochs}] "
                      f"Train Loss: {train_loss:.4f} Acc: {train_acc:.2f}% | "
                      f"Test Loss: {test_loss:.4f} Acc: {test_acc:.2f}%")
            
            # 保存最佳模型
            if test_acc > best_acc:
                best_acc = test_acc
                self.best_model_state = self.model.state_dict()
        
        print(f"\n{Colors.GREEN}✓ 训练完成{Colors.END}")
        print(f"  最佳测试准确率: {best_acc:.2f}%")
        
        # 加载最佳模型
        self.model.load_state_dict(self.best_model_state)
        
        return True
        
    def save_model(self, filename="qos_classifier.pth"):
        """保存模型"""
        output_file = self.output_dir / filename
        
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'feature_mean': self.feature_mean,
            'feature_std': self.feature_std,
            'model_config': {
                'input_dim': 4,
                'hidden_dim': 16,
                'output_dim': 2
            }
        }, output_file)
        
        print(f"{Colors.GREEN}✓ 模型已保存: {output_file}{Colors.END}")
        
        # 同时保存为 ONNX 格式 (可选)
        try:
            onnx_file = self.output_dir / filename.replace('.pth', '.onnx')
            dummy_input = torch.randn(1, 4).to(self.device)
            torch.onnx.export(
                self.model,
                dummy_input,
                onnx_file,
                input_names=['input'],
                output_names=['output'],
                dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}
            )
            print(f"{Colors.GREEN}✓ ONNX 模型已保存: {onnx_file}{Colors.END}")
        except Exception as e:
            print(f"{Colors.YELLOW}警告: ONNX 导出失败: {e}{Colors.END}")
        
        return True
        
    def print_model_info(self):
        """打印模型信息"""
        print(f"\n{Colors.BLUE}模型信息:{Colors.END}")
        print(f"  架构: 4 -> 16 -> 2")
        
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        print(f"  总参数数: {total_params}")
        print(f"  可训练参数: {trainable_params}")
        
        # 打印权重形状
        print(f"  权重形状:")
        for name, param in self.model.named_parameters():
            print(f"    {name}: {list(param.shape)}")

def main():
    parser = argparse.ArgumentParser(description='Suanzi 模型训练脚本')
    parser.add_argument('-d', '--data', required=True,
                       help='训练数据文件 (.npz)')
    parser.add_argument('-o', '--output', default='./models',
                       help='输出目录 (默认: ./models)')
    parser.add_argument('-e', '--epochs', type=int, default=50,
                       help='训练轮数 (默认: 50)')
    parser.add_argument('-b', '--batch-size', type=int, default=64,
                       help='批大小 (默认: 64)')
    parser.add_argument('-lr', '--learning-rate', type=float, default=0.001,
                       help='学习率 (默认: 0.001)')
    parser.add_argument('--device', default='cpu',
                       help='设备 (cpu/cuda, 默认: cpu)')
    
    args = parser.parse_args()
    
    trainer = SuanziTrainer(
        data_file=args.data,
        output_dir=args.output,
        device=args.device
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
