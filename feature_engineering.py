# -*- coding: utf-8 -*-
"""
特征工程模块：特征重要性、递归特征消除（RFE）
"""
import pandas as pd
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import RFECV
from sklearn.model_selection import cross_val_score

class FeatureEngineeringApp:
    def __init__(self, parent):
        self.parent = parent
        self.frame = ttk.Frame(parent)
        self.frame.pack(fill=tk.BOTH, expand=True)

        self.X_train = None
        self.y_train = None
        self.X_test = None
        self.y_test = None

        self.create_widgets()

    def create_widgets(self):
        top_frame = ttk.Frame(self.frame)
        top_frame.pack(pady=10)

        ttk.Button(top_frame, text="加载训练数据", command=self.load_data).pack(side=tk.LEFT, padx=5)
        ttk.Button(top_frame, text="特征重要性（随机森林）", command=self.feature_importance).pack(side=tk.LEFT, padx=5)
        ttk.Button(top_frame, text="递归特征消除（RFE）", command=self.rfe_selection).pack(side=tk.LEFT, padx=5)
        ttk.Button(top_frame, text="保存特征选择结果", command=self.save_selected).pack(side=tk.LEFT, padx=5)

        self.info_text = tk.Text(self.frame, height=20, width=100)
        self.info_text.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        scrollbar = ttk.Scrollbar(self.frame, orient=tk.VERTICAL, command=self.info_text.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.info_text.config(yscrollcommand=scrollbar.set)

    def log(self, msg):
        self.info_text.insert(tk.END, msg + "\n")
        self.info_text.see(tk.END)

    def load_data(self):
        file_path = filedialog.askopenfilename(title="选择预处理后的训练数据文件", filetypes=[("Excel files", "*.xlsx")])
        if not file_path:
            return
        try:
            df = pd.read_excel(file_path, engine='openpyxl')
            # 假设第一列是目标变量
            self.y_train = df.iloc[:, 0]
            self.X_train = df.iloc[:, 1:]
            self.log(f"加载训练数据成功，{len(self.X_train)} 样本，{len(self.X_train.columns)} 特征")
        except Exception as e:
            messagebox.showerror("错误", str(e))

    def feature_importance(self):
        if self.X_train is None:
            messagebox.showwarning("警告", "请先加载训练数据")
            return
        self.log("计算随机森林特征重要性...")
        rf = RandomForestRegressor(n_estimators=100, random_state=42)
        rf.fit(self.X_train, self.y_train)
        importances = rf.feature_importances_
        indices = np.argsort(importances)[::-1]
        # 显示
        self.log("特征重要性排序:")
        for i in range(min(20, len(indices))):
            self.log(f"{i+1}. {self.X_train.columns[indices[i]]}: {importances[indices[i]]:.4f}")
        # 绘图
        plt.figure(figsize=(10,6))
        plt.title("Feature Importances")
        plt.bar(range(len(indices[:20])), importances[indices[:20]], align="center")
        plt.xticks(range(len(indices[:20])), self.X_train.columns[indices[:20]], rotation=90)
        plt.tight_layout()
        plt.show()

    def rfe_selection(self):
        if self.X_train is None:
            messagebox.showwarning("警告", "请先加载训练数据")
            return
        self.log("开始递归特征消除（RFE）...")
        rf = RandomForestRegressor(n_estimators=50, random_state=42)
        # 使用RFECV自动选择最优特征数
        rfecv = RFECV(estimator=rf, step=1, cv=5, scoring='neg_mean_squared_error', min_features_to_select=1)
        rfecv.fit(self.X_train, self.y_train)
        # 输出最优特征数
        opt_n_features = rfecv.n_features_
        self.log(f"最优特征数: {opt_n_features}")
        selected_mask = rfecv.support_
        selected_features = self.X_train.columns[selected_mask].tolist()
        self.log("选中的特征:")
        for feat in selected_features:
            self.log(f"  {feat}")
        # 保存选中的特征列表
        self.selected_features = selected_features
        self.log("RFE完成，可以使用'保存特征选择结果'按钮保存选中的特征列表")

    def save_selected(self):
        if not hasattr(self, 'selected_features'):
            messagebox.showwarning("警告", "请先运行RFE获得选中的特征")
            return
        save_path = filedialog.asksaveasfilename(defaultextension=".txt", filetypes=[("Text files", "*.txt")])
        if save_path:
            with open(save_path, 'w', encoding='utf-8') as f:
                for feat in self.selected_features:
                    f.write(feat + "\n")
            self.log(f"选中的特征列表已保存至 {save_path}")