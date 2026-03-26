# -*- coding: utf-8 -*-
"""
模型训练模块：支持多种算法、超参数优化、评估
"""
import pandas as pd
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import threading
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.metrics import mean_squared_error, r2_score

from utils import compute_rmse, compute_r2

class ModelTrainingApp:
    def __init__(self, parent):
        self.parent = parent
        self.frame = ttk.Frame(parent)
        self.frame.pack(fill=tk.BOTH, expand=True)

        self.X_train = None
        self.y_train = None
        self.X_test = None
        self.y_test = None
        self.model = None
        self.selected_features = None

        self.create_widgets()

    def create_widgets(self):
        top_frame = ttk.Frame(self.frame)
        top_frame.pack(pady=10)

        ttk.Button(top_frame, text="加载训练数据", command=self.load_train).pack(side=tk.LEFT, padx=5)
        ttk.Button(top_frame, text="加载测试数据", command=self.load_test).pack(side=tk.LEFT, padx=5)
        ttk.Button(top_frame, text="加载特征选择结果", command=self.load_selected_features).pack(side=tk.LEFT, padx=5)

        # 算法选择
        self.algo_var = tk.StringVar(value="RandomForest")
        algo_frame = ttk.LabelFrame(top_frame, text="选择算法")
        algo_frame.pack(side=tk.LEFT, padx=5)
        ttk.Radiobutton(algo_frame, text="随机森林", variable=self.algo_var, value="RandomForest").pack(side=tk.LEFT)
        ttk.Radiobutton(algo_frame, text="XGBoost", variable=self.algo_var, value="XGBoost").pack(side=tk.LEFT)
        ttk.Radiobutton(algo_frame, text="支持向量机", variable=self.algo_var, value="SVM").pack(side=tk.LEFT)
        ttk.Radiobutton(algo_frame, text="多层感知机", variable=self.algo_var, value="MLP").pack(side=tk.LEFT)

        ttk.Button(top_frame, text="超参数优化（网格搜索）", command=self.hyperopt).pack(side=tk.LEFT, padx=5)
        ttk.Button(top_frame, text="训练模型", command=self.train_model).pack(side=tk.LEFT, padx=5)
        ttk.Button(top_frame, text="评估模型", command=self.evaluate_model).pack(side=tk.LEFT, padx=5)
        ttk.Button(top_frame, text="保存模型", command=self.save_model).pack(side=tk.LEFT, padx=5)

        self.info_text = tk.Text(self.frame, height=20, width=100)
        self.info_text.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        scrollbar = ttk.Scrollbar(self.frame, orient=tk.VERTICAL, command=self.info_text.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.info_text.config(yscrollcommand=scrollbar.set)

    def log(self, msg):
        self.info_text.insert(tk.END, msg + "\n")
        self.info_text.see(tk.END)

    def load_train(self):
        file_path = filedialog.askopenfilename(title="选择训练数据", filetypes=[("Excel files", "*.xlsx")])
        if not file_path:
            return
        try:
            df = pd.read_excel(file_path, engine='openpyxl')
            self.y_train = df.iloc[:, 0]
            self.X_train = df.iloc[:, 1:]
            self.log(f"训练数据加载成功，{len(self.X_train)} 样本，{len(self.X_train.columns)} 特征")
        except Exception as e:
            messagebox.showerror("错误", str(e))

    def load_test(self):
        file_path = filedialog.askopenfilename(title="选择测试数据", filetypes=[("Excel files", "*.xlsx")])
        if not file_path:
            return
        try:
            df = pd.read_excel(file_path, engine='openpyxl')
            self.y_test = df.iloc[:, 0]
            self.X_test = df.iloc[:, 1:]
            self.log(f"测试数据加载成功，{len(self.X_test)} 样本")
        except Exception as e:
            messagebox.showerror("错误", str(e))

    def load_selected_features(self):
        file_path = filedialog.askopenfilename(title="选择特征选择结果文件", filetypes=[("Text files", "*.txt")])
        if not file_path:
            return
        with open(file_path, 'r', encoding='utf-8') as f:
            self.selected_features = [line.strip() for line in f.readlines()]
        self.log(f"加载特征选择结果，共 {len(self.selected_features)} 个特征")
        if self.X_train is not None:
            # 检查特征是否存在于训练集中
            missing = [f for f in self.selected_features if f not in self.X_train.columns]
            if missing:
                self.log(f"警告：以下特征不在训练集中: {missing}")

    def hyperopt(self):
        if self.X_train is None or self.y_train is None:
            messagebox.showwarning("警告", "请先加载训练数据")
            return
        algo = self.algo_var.get()
        self.log(f"开始对 {algo} 进行网格搜索...")
        # 如果存在特征选择结果，则使用选中的特征
        if self.selected_features:
            X = self.X_train[self.selected_features]
        else:
            X = self.X_train
        # 定义参数网格
        if algo == "RandomForest":
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [None, 10, 20],
                'min_samples_split': [2, 5]
            }
            base_model = RandomForestRegressor(random_state=42)
        elif algo == "XGBoost":
            param_grid = {
                'n_estimators': [50, 100],
                'max_depth': [3, 6],
                'learning_rate': [0.01, 0.1]
            }
            base_model = XGBRegressor(random_state=42)
        elif algo == "SVM":
            param_grid = {
                'C': [0.1, 1, 10],
                'epsilon': [0.01, 0.1],
                'kernel': ['rbf']
            }
            base_model = SVR()
        else:  # MLP
            param_grid = {
                'hidden_layer_sizes': [(50,), (100,), (50,50)],
                'alpha': [0.0001, 0.001],
                'learning_rate_init': [0.001, 0.01]
            }
            base_model = MLPRegressor(max_iter=500, random_state=42)

        # 执行网格搜索（交叉验证）
        gs = GridSearchCV(base_model, param_grid, cv=5, scoring='neg_mean_squared_error', n_jobs=-1)
        gs.fit(X, self.y_train)
        self.best_params = gs.best_params_
        self.log(f"最佳参数: {self.best_params}")
        self.best_model = gs.best_estimator_
        self.log("超参数优化完成")

    def train_model(self):
        if self.X_train is None or self.y_train is None:
            messagebox.showwarning("警告", "请先加载训练数据")
            return
        # 如果已经有最佳模型（经过超参数优化），则直接使用
        if hasattr(self, 'best_model') and self.best_model is not None:
            self.model = self.best_model
            self.log("使用最佳参数模型进行训练...")
        else:
            algo = self.algo_var.get()
            self.log(f"训练 {algo} 模型（默认参数）...")
            if algo == "RandomForest":
                self.model = RandomForestRegressor(n_estimators=100, random_state=42)
            elif algo == "XGBoost":
                self.model = XGBRegressor(n_estimators=100, random_state=42)
            elif algo == "SVM":
                self.model = SVR()
            else:
                self.model = MLPRegressor(hidden_layer_sizes=(100,), max_iter=500, random_state=42)
        # 使用特征选择后的特征
        if self.selected_features:
            X_train_used = self.X_train[self.selected_features]
        else:
            X_train_used = self.X_train
        self.model.fit(X_train_used, self.y_train)
        self.log("模型训练完成")

    def evaluate_model(self):
        if self.model is None:
            messagebox.showwarning("警告", "请先训练模型")
            return
        if self.X_test is None or self.y_test is None:
            messagebox.showwarning("警告", "请先加载测试数据")
            return
        # 使用与训练相同的特征集
        if self.selected_features:
            X_test_used = self.X_test[self.selected_features]
        else:
            X_test_used = self.X_test
        y_pred = self.model.predict(X_test_used)
        rmse = compute_rmse(self.y_test, y_pred)
        r2 = compute_r2(self.y_test, y_pred)
        self.log(f"测试集评估结果:")
        self.log(f"  RMSE: {rmse:.4f}")
        self.log(f"  R²: {r2:.4f}")

        # 绘制预测值与真实值对比图
        plt.figure(figsize=(8,6))
        plt.scatter(self.y_test, y_pred, alpha=0.5)
        plt.plot([self.y_test.min(), self.y_test.max()], [self.y_test.min(), self.y_test.max()], 'r--')
        plt.xlabel("真实值")
        plt.ylabel("预测值")
        plt.title(f"预测 vs 真实 (RMSE={rmse:.2f}, R²={r2:.2f})")
        plt.tight_layout()
        plt.show()

    def save_model(self):
        if self.model is None:
            messagebox.showwarning("警告", "请先训练模型")
            return
        import joblib
        file_path = filedialog.asksaveasfilename(defaultextension=".pkl", filetypes=[("Pickle files", "*.pkl")])
        if file_path:
            joblib.dump(self.model, file_path)
            self.log(f"模型已保存至 {file_path}")