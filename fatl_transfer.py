# -*- coding: utf-8 -*-
"""
FATL 迁移学习模块：特征对齐迁移学习，用于少量样本新区块快速适配
"""
import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
import joblib
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import threading

# 检查 torch 是否可用
try:
    import torch
except ImportError:
    messagebox.showerror("错误", "未安装 PyTorch，请先安装：pip install torch")

# ---------- 定义简单的神经网络模型 ----------
class SimpleMLP(nn.Module):
    """一个简单的多层感知机，用于模拟源域模型和目标域适配"""
    def __init__(self, input_dim, hidden_dims=[64, 32], output_dim=1):
        super(SimpleMLP, self).__init__()
        layers = []
        prev_dim = input_dim
        for hdim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hdim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.1))
            prev_dim = hdim
        layers.append(nn.Linear(prev_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

    def get_features(self, x):
        """获取倒数第二层特征（用于分布对齐）"""
        for i, layer in enumerate(self.net):
            x = layer(x)
            if i == len(self.net) - 2:  # 输出层前一层
                return x
        return x

# ---------- 主界面类 ----------
class FATLTransferApp:
    def __init__(self, parent):
        self.parent = parent
        self.frame = ttk.Frame(parent)
        self.frame.pack(fill=tk.BOTH, expand=True)

        # 数据存储
        self.source_model = None          # 预训练源域模型
        self.stat_library = None           # 特征统计库 {block: {stage: (mean, std)}}
        self.X_target = None               # 目标域特征 (训练+测试)
        self.y_target = None               # 目标域标签
        self.X_train = None
        self.y_train = None
        self.X_test = None
        self.y_test = None
        self.input_dim = None

        # 参数
        self.gamma = 0.5                   # 对齐损失权重
        self.epochs_stage1 = 10            # 第一阶段轮数
        self.epochs_stage2 = 20            # 第二阶段轮数
        self.lr = 0.001
        self.batch_size = 16
        self.similar_blocks = []           # 相似区块列表（用于对齐）

        # 界面
        self.create_widgets()

    def create_widgets(self):
        top_frame = ttk.Frame(self.frame)
        top_frame.pack(pady=10)

        # 加载源域模型
        ttk.Button(top_frame, text="加载源域预训练模型", command=self.load_source_model).pack(side=tk.LEFT, padx=5)
        # 加载特征统计库
        ttk.Button(top_frame, text="加载特征统计库", command=self.load_stat_library).pack(side=tk.LEFT, padx=5)
        # 加载目标域数据
        ttk.Button(top_frame, text="加载目标域少量样本", command=self.load_target_data).pack(side=tk.LEFT, padx=5)

        # 参数设置区域
        param_frame = ttk.LabelFrame(top_frame, text="FATL 参数")
        param_frame.pack(side=tk.LEFT, padx=5)

        ttk.Label(param_frame, text="对齐损失权重 γ:").grid(row=0, column=0, padx=2, pady=2)
        self.gamma_entry = ttk.Entry(param_frame, width=8)
        self.gamma_entry.insert(0, "0.5")
        self.gamma_entry.grid(row=0, column=1, padx=2, pady=2)

        ttk.Label(param_frame, text="第一阶段轮数:").grid(row=1, column=0, padx=2, pady=2)
        self.epoch1_entry = ttk.Entry(param_frame, width=8)
        self.epoch1_entry.insert(0, "10")
        self.epoch1_entry.grid(row=1, column=1, padx=2, pady=2)

        ttk.Label(param_frame, text="第二阶段轮数:").grid(row=2, column=0, padx=2, pady=2)
        self.epoch2_entry = ttk.Entry(param_frame, width=8)
        self.epoch2_entry.insert(0, "20")
        self.epoch2_entry.grid(row=2, column=1, padx=2, pady=2)

        ttk.Label(param_frame, text="学习率:").grid(row=3, column=0, padx=2, pady=2)
        self.lr_entry = ttk.Entry(param_frame, width=8)
        self.lr_entry.insert(0, "0.001")
        self.lr_entry.grid(row=3, column=1, padx=2, pady=2)

        ttk.Button(top_frame, text="开始 FATL 微调", command=self.start_fatl).pack(side=tk.LEFT, padx=5)
        ttk.Button(top_frame, text="评估模型", command=self.evaluate).pack(side=tk.LEFT, padx=5)
        ttk.Button(top_frame, text="保存微调后模型", command=self.save_model).pack(side=tk.LEFT, padx=5)

        # 信息显示区
        self.info_text = tk.Text(self.frame, height=20, width=100)
        self.info_text.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        scrollbar = ttk.Scrollbar(self.frame, orient=tk.VERTICAL, command=self.info_text.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.info_text.config(yscrollcommand=scrollbar.set)

    def log(self, msg):
        self.info_text.insert(tk.END, msg + "\n")
        self.info_text.see(tk.END)

    def load_source_model(self):
        """加载预训练的源域模型（PyTorch 模型文件 .pth）"""
        file_path = filedialog.askopenfilename(title="选择源域模型文件", filetypes=[("PyTorch model", "*.pth")])
        if not file_path:
            return
        try:
            # 注意：需要知道输入维度，这里暂时无法确定，需要用户提供或从统计库推断
            # 我们假设用户会先加载统计库，从中获取输入维度
            if self.stat_library is not None:
                # 从统计库中获取第一个区块的均值，推断维度
                first_block = list(self.stat_library.keys())[0]
                first_stage = list(self.stat_library[first_block].keys())[0]
                mean = self.stat_library[first_block][first_stage][0]
                self.input_dim = len(mean)
                self.source_model = SimpleMLP(self.input_dim)
                self.source_model.load_state_dict(torch.load(file_path, map_location='cpu'))
                self.source_model.eval()
                self.log(f"源域模型加载成功，输入维度 {self.input_dim}")
            else:
                messagebox.showwarning("警告", "请先加载特征统计库以获取输入维度")
        except Exception as e:
            messagebox.showerror("错误", f"模型加载失败: {e}")

    def load_stat_library(self):
        """加载特征统计库（.pkl 文件）"""
        file_path = filedialog.askopenfilename(title="选择特征统计库文件", filetypes=[("Pickle files", "*.pkl")])
        if not file_path:
            return
        try:
            self.stat_library = joblib.load(file_path)
            self.log(f"特征统计库加载成功，包含区块: {list(self.stat_library.keys())}")
        except Exception as e:
            messagebox.showerror("错误", f"加载失败: {e}")

    def load_target_data(self):
        """加载目标域少量样本（Excel，第一列为目标变量）"""
        file_path = filedialog.askopenfilename(title="选择目标域样本文件", filetypes=[("Excel files", "*.xlsx")])
        if not file_path:
            return
        try:
            df = pd.read_excel(file_path, engine='openpyxl')
            self.y_target = df.iloc[:, 0]
            self.X_target = df.iloc[:, 1:]
            self.log(f"目标域数据加载成功，样本数 {len(self.X_target)}，特征数 {len(self.X_target.columns)}")
        except Exception as e:
            messagebox.showerror("错误", f"加载失败: {e}")

    def split_target_data(self, test_ratio=0.2):
        """划分目标域为训练集和测试集（按时间顺序或随机）"""
        if self.X_target is None:
            return
        # 简单随机划分（实际应用中可按时间）
        from sklearn.model_selection import train_test_split
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X_target, self.y_target, test_size=test_ratio, random_state=42
        )
        self.log(f"划分后训练集: {len(self.X_train)} 样本，测试集: {len(self.X_test)} 样本")

    def start_fatl(self):
        """启动 FATL 流程（两阶段微调）"""
        if self.source_model is None:
            messagebox.showwarning("警告", "请先加载源域模型")
            return
        if self.stat_library is None:
            messagebox.showwarning("警告", "请先加载特征统计库")
            return
        if self.X_target is None:
            messagebox.showwarning("警告", "请先加载目标域数据")
            return

        # 读取参数
        try:
            self.gamma = float(self.gamma_entry.get())
            self.epochs_stage1 = int(self.epoch1_entry.get())
            self.epochs_stage2 = int(self.epoch2_entry.get())
            self.lr = float(self.lr_entry.get())
        except:
            messagebox.showerror("错误", "参数格式错误")
            return

        # 划分数据
        self.split_target_data()

        # 将数据转为 PyTorch Tensor
        X_train_t = torch.tensor(self.X_train.values, dtype=torch.float32)
        y_train_t = torch.tensor(self.y_train.values, dtype=torch.float32).view(-1, 1)
        X_test_t = torch.tensor(self.X_test.values, dtype=torch.float32)
        y_test_t = torch.tensor(self.y_test.values, dtype=torch.float32).view(-1, 1)

        # 准备数据加载器
        train_dataset = TensorDataset(X_train_t, y_train_t)
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)

        # 确定相似区块（这里假设用户手动选择，或自动根据某种相似度选择）
        # 为了简化，我们弹出对话框让用户选择相似区块
        self.choose_similar_blocks()

        if not self.similar_blocks:
            messagebox.showwarning("警告", "未选择相似区块，将使用所有源域统计库的平均")
            # 使用所有区块的平均
            target_mean = np.zeros(self.input_dim)
            target_std = np.ones(self.input_dim)
            for block in self.stat_library:
                for stage in self.stat_library[block]:
                    mean, std = self.stat_library[block][stage]
                    target_mean += mean
                    target_std += std
            target_mean /= len(self.stat_library)
            target_std /= len(self.stat_library)
            target_mean_t = torch.tensor(target_mean, dtype=torch.float32)
            target_std_t = torch.tensor(target_std, dtype=torch.float32)
        else:
            # 取相似区块对应阶段的平均
            # 需要用户指定阶段标签（这里简单取第一个区块的阶段）
            # 实际应用中应从样本中提取阶段标签
            stage = list(self.stat_library[self.similar_blocks[0]].keys())[0]
            means = []
            stds = []
            for block in self.similar_blocks:
                if stage in self.stat_library[block]:
                    mean, std = self.stat_library[block][stage]
                    means.append(mean)
                    stds.append(std)
                else:
                    # 如果该区块没有这个阶段，跳过
                    pass
            if means:
                target_mean = np.mean(means, axis=0)
                target_std = np.mean(stds, axis=0)
            else:
                target_mean = np.zeros(self.input_dim)
                target_std = np.ones(self.input_dim)
            target_mean_t = torch.tensor(target_mean, dtype=torch.float32)
            target_std_t = torch.tensor(target_std, dtype=torch.float32)

        # 复制源域模型作为目标模型
        self.target_model = SimpleMLP(self.input_dim)
        self.target_model.load_state_dict(self.source_model.state_dict())

        # 第一阶段：冻结除适配器以外的所有层（这里我们冻结全部，只训练输出层）
        # 为了模拟适配器，我们可以添加一个小的线性层作为适配器，但为了简单，这里我们只训练输出层
        # 但为了体现对齐损失，我们需要获取特征（倒数第二层输出），并计算其分布差异
        # 这里我们只训练输出层，并计算特征分布与目标分布的差异

        # 冻结所有层（除了输出层）
        for param in self.target_model.parameters():
            param.requires_grad = False
        # 解冻输出层
        for param in self.target_model.net[-1].parameters():
            param.requires_grad = True

        # 定义优化器
        optimizer = optim.Adam(filter(lambda p: p.requires_grad, self.target_model.parameters()), lr=self.lr)
        # 定义损失函数
        mse_loss = nn.MSELoss()
        def alignment_loss(features):
            # features: (batch, dim)
            # 计算当前 batch 特征的均值和标准差
            batch_mean = features.mean(dim=0)
            batch_std = features.std(dim=0)
            # 与目标分布计算 MSE 损失
            loss_mean = ((batch_mean - target_mean_t) ** 2).mean()
            loss_std = ((batch_std - target_std_t) ** 2).mean()
            return loss_mean + loss_std

        # 第一阶段训练
        self.log("开始第一阶段训练（特征分布对齐）...")
        self.target_model.train()
        for epoch in range(self.epochs_stage1):
            total_loss = 0.0
            for X_batch, y_batch in train_loader:
                optimizer.zero_grad()
                features = self.target_model.get_features(X_batch)
                pred = self.target_model.net[-1](features)  # 只通过输出层
                loss_mse = mse_loss(pred, y_batch)
                loss_align = alignment_loss(features)
                loss = loss_mse + self.gamma * loss_align
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            self.log(f"Epoch {epoch+1}/{self.epochs_stage1}, Loss: {total_loss/len(train_loader):.4f}")

        # 第二阶段：解冻所有层，继续微调（仅MSE损失）
        self.log("开始第二阶段训练（主任务微调）...")
        for param in self.target_model.parameters():
            param.requires_grad = True
        optimizer = optim.Adam(self.target_model.parameters(), lr=self.lr * 0.1)  # 降低学习率
        self.target_model.train()
        for epoch in range(self.epochs_stage2):
            total_loss = 0.0
            for X_batch, y_batch in train_loader:
                optimizer.zero_grad()
                pred = self.target_model(X_batch)
                loss = mse_loss(pred, y_batch)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            self.log(f"Epoch {epoch+1}/{self.epochs_stage2}, Loss: {total_loss/len(train_loader):.4f}")

        self.log("FATL 微调完成")
        # 评估
        self.evaluate()

    def choose_similar_blocks(self):
        """弹出对话框让用户选择相似区块"""
        if not self.stat_library:
            return
        blocks = list(self.stat_library.keys())
        dialog = tk.Toplevel(self.frame)
        dialog.title("选择相似区块")
        dialog.geometry("300x300")
        ttk.Label(dialog, text="选择与目标区块相似的源区块（可多选）").pack(pady=5)
        listbox = tk.Listbox(dialog, selectmode=tk.MULTIPLE)
        for b in blocks:
            listbox.insert(tk.END, b)
        listbox.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        def on_ok():
            selected = [listbox.get(idx) for idx in listbox.curselection()]
            self.similar_blocks = selected
            self.log(f"已选择相似区块: {selected}")
            dialog.destroy()
        ttk.Button(dialog, text="确定", command=on_ok).pack(pady=5)

    def evaluate(self):
        """在测试集上评估微调后的模型"""
        if not hasattr(self, 'target_model') or self.target_model is None:
            messagebox.showwarning("警告", "请先完成 FATL 微调")
            return
        if self.X_test is None or self.y_test is None:
            messagebox.showwarning("警告", "未找到测试数据")
            return

        X_test_t = torch.tensor(self.X_test.values, dtype=torch.float32)
        y_test_t = torch.tensor(self.y_test.values, dtype=torch.float32).view(-1, 1)

        self.target_model.eval()
        with torch.no_grad():
            y_pred = self.target_model(X_test_t).numpy().flatten()
        y_true = y_test_t.numpy().flatten()

        from sklearn.metrics import mean_squared_error, r2_score
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        r2 = r2_score(y_true, y_pred)

        self.log(f"测试集评估结果:")
        self.log(f"  RMSE: {rmse:.4f}")
        self.log(f"  R²: {r2:.4f}")

        # 绘图
        plt.figure(figsize=(6,5))
        plt.scatter(y_true, y_pred, alpha=0.6)
        plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--')
        plt.xlabel("真实值")
        plt.ylabel("预测值")
        plt.title(f"FATL 微调后模型预测 (RMSE={rmse:.2f}, R²={r2:.2f})")
        plt.tight_layout()
        plt.show()

    def save_model(self):
        """保存微调后的模型"""
        if not hasattr(self, 'target_model') or self.target_model is None:
            messagebox.showwarning("警告", "请先完成 FATL 微调")
            return
        file_path = filedialog.asksaveasfilename(defaultextension=".pth", filetypes=[("PyTorch model", "*.pth")])
        if file_path:
            torch.save(self.target_model.state_dict(), file_path)
            self.log(f"微调后模型已保存至 {file_path}")