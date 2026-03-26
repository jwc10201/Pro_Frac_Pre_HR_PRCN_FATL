# -*- coding: utf-8 -*-
"""
数据预处理模块：加载、缺失处理、异常值、标准化、编码等
"""
import pandas as pd
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import threading
import matplotlib.pyplot as plt

from utils import (
    load_data, save_data, check_missing, impute_missing,
    standardize_features, encode_categorical, split_temporal_data
)

class DataPreprocessingApp:
    def __init__(self, parent):
        self.parent = parent
        self.frame = ttk.Frame(parent)
        self.frame.pack(fill=tk.BOTH, expand=True)

        # 数据存储
        self.df_raw = None
        self.X = None
        self.y = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = None
        self.encoder = None
        self.categorical_cols = []

        # 界面元素
        self.create_widgets()

    def create_widgets(self):
        # 顶部按钮
        top_frame = ttk.Frame(self.frame)
        top_frame.pack(pady=10)

        ttk.Button(top_frame, text="加载数据", command=self.load_data).pack(side=tk.LEFT, padx=5)
        ttk.Button(top_frame, text="缺失值分析", command=self.missing_analysis).pack(side=tk.LEFT, padx=5)
        ttk.Button(top_frame, text="异常值处理", command=self.outlier_handling).pack(side=tk.LEFT, padx=5)
        ttk.Button(top_frame, text="缺失值插补", command=self.missing_imputation).pack(side=tk.LEFT, padx=5)
        ttk.Button(top_frame, text="标准化与编码", command=self.preprocess).pack(side=tk.LEFT, padx=5)
        ttk.Button(top_frame, text="保存预处理数据", command=self.save_preprocessed).pack(side=tk.LEFT, padx=5)

        # 信息显示区域
        self.info_text = tk.Text(self.frame, height=20, width=100)
        self.info_text.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # 滚动条
        scrollbar = ttk.Scrollbar(self.frame, orient=tk.VERTICAL, command=self.info_text.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.info_text.config(yscrollcommand=scrollbar.set)

    def log(self, msg):
        self.info_text.insert(tk.END, msg + "\n")
        self.info_text.see(tk.END)

    def load_data(self):
        file_path = filedialog.askopenfilename(title="选择Excel文件", filetypes=[("Excel files", "*.xlsx")])
        if not file_path:
            return
        try:
            X, y, df = load_data(file_path)
            self.df_raw = df
            self.X = X
            self.y = y
            self.log(f"数据加载成功，共 {len(df)} 行，{len(df.columns)} 列")
            self.log(f"特征列: {list(X.columns)}")
            self.log(f"目标列: {y.name}")
            # 自动检测类别列（简单规则：object类型且唯一值小于10）
            self.categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
            self.log(f"检测到的类别特征: {self.categorical_cols}")
        except Exception as e:
            messagebox.showerror("错误", str(e))
            self.log(f"加载失败: {e}")

    def missing_analysis(self):
        if self.df_raw is None:
            messagebox.showwarning("警告", "请先加载数据")
            return
        missing_ratio = self.df_raw.isnull().mean()
        high_missing = missing_ratio[missing_ratio > 0.2]
        if len(high_missing) > 0:
            self.log("缺失率超过20%的特征:")
            for col, ratio in high_missing.items():
                self.log(f"  {col}: {ratio:.2%}")
        else:
            self.log("无缺失率超过20%的特征")

    def outlier_handling(self):
        if self.df_raw is None:
            messagebox.showwarning("警告", "请先加载数据")
            return
        # 简单处理：基于IQR去除异常值（仅对数值列）
        num_cols = self.df_raw.select_dtypes(include=[np.number]).columns
        before = len(self.df_raw)
        Q1 = self.df_raw[num_cols].quantile(0.25)
        Q3 = self.df_raw[num_cols].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        mask = ((self.df_raw[num_cols] >= lower) & (self.df_raw[num_cols] <= upper)).all(axis=1)
        self.df_raw = self.df_raw[mask]
        self.X = self.df_raw.iloc[:, 1:]
        self.y = self.df_raw.iloc[:, 0]
        after = len(self.df_raw)
        self.log(f"异常值处理完成，删除 {before - after} 行，剩余 {after} 行")

    def missing_imputation(self):
        if self.df_raw is None:
            messagebox.showwarning("警告", "请先加载数据")
            return
        # 自动区分数值和类别
        num_cols = self.df_raw.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = self.df_raw.select_dtypes(include=['object']).columns.tolist()
        # 去除目标列
        target_name = self.y.name
        if target_name in num_cols:
            num_cols.remove(target_name)
        if target_name in cat_cols:
            cat_cols.remove(target_name)
        try:
            self.df_raw = impute_missing(self.df_raw, cat_cols, num_cols)
            self.X = self.df_raw.iloc[:, 1:]
            self.y = self.df_raw.iloc[:, 0]
            self.log("缺失值插补完成")
        except Exception as e:
            messagebox.showerror("错误", f"插补失败: {e}")

    def preprocess(self):
        if self.X is None:
            messagebox.showwarning("警告", "请先加载并完成缺失处理")
            return
        # 划分训练测试集（按时间，需指定日期列；若无，按随机划分）
        # 这里简化：随机划分
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(self.X, self.y, test_size=0.2, random_state=42)
        # 标准化数值列
        num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
        if num_cols:
            X_train, X_test, self.scaler = standardize_features(X_train, X_test, num_cols)
        # 编码类别
        cat_cols = X_train.select_dtypes(include=['object']).columns.tolist()
        if cat_cols:
            X_train, X_test, self.encoder = encode_categorical(X_train, X_test, cat_cols)

        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test

        self.log("预处理完成")
        self.log(f"训练集: {len(X_train)} 样本，{len(X_train.columns)} 特征")
        self.log(f"测试集: {len(X_test)} 样本")

    def save_preprocessed(self):
        if self.X_train is None:
            messagebox.showwarning("警告", "请先完成预处理")
            return
        # 保存训练集和测试集
        train_df = pd.concat([self.y_train, self.X_train], axis=1)
        test_df = pd.concat([self.y_test, self.X_test], axis=1)
        save_path = filedialog.asksaveasfilename(defaultextension=".xlsx", filetypes=[("Excel files", "*.xlsx")])
        if save_path:
            try:
                with pd.ExcelWriter(save_path, engine='openpyxl') as writer:
                    train_df.to_excel(writer, sheet_name='train', index=False)
                    test_df.to_excel(writer, sheet_name='test', index=False)
                self.log(f"预处理数据已保存至 {save_path}")
            except Exception as e:
                messagebox.showerror("错误", f"保存失败: {e}")