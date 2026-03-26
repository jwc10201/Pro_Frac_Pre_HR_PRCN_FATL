# -*- coding: utf-8 -*-
"""
SHAP分析模块：模型可解释性分析
"""
import numpy as np
import pandas as pd
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import matplotlib.pyplot as plt
import shap

class ShapAnalysisApp:
    def __init__(self, parent):
        self.parent = parent
        self.frame = ttk.Frame(parent)
        self.frame.pack(fill=tk.BOTH, expand=True)

        self.model = None
        self.X_train = None
        self.X_test = None
        self.feature_names = None

        self.create_widgets()

    def create_widgets(self):
        top_frame = ttk.Frame(self.frame)
        top_frame.pack(pady=10)

        ttk.Button(top_frame, text="加载模型", command=self.load_model).pack(side=tk.LEFT, padx=5)
        ttk.Button(top_frame, text="加载训练数据", command=self.load_train).pack(side=tk.LEFT, padx=5)
        ttk.Button(top_frame, text="加载测试数据", command=self.load_test).pack(side=tk.LEFT, padx=5)
        ttk.Button(top_frame, text="SHAP概要图", command=self.shap_summary).pack(side=tk.LEFT, padx=5)
        ttk.Button(top_frame, text="特征依赖图", command=self.shap_dependence).pack(side=tk.LEFT, padx=5)
        ttk.Button(top_frame, text="单个样本解释", command=self.single_explanation).pack(side=tk.LEFT, padx=5)

        self.info_text = tk.Text(self.frame, height=20, width=100)
        self.info_text.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        scrollbar = ttk.Scrollbar(self.frame, orient=tk.VERTICAL, command=self.info_text.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.info_text.config(yscrollcommand=scrollbar.set)

    def log(self, msg):
        self.info_text.insert(tk.END, msg + "\n")
        self.info_text.see(tk.END)

    def load_model(self):
        import joblib
        file_path = filedialog.askopenfilename(title="选择模型文件", filetypes=[("Pickle files", "*.pkl")])
        if not file_path:
            return
        try:
            self.model = joblib.load(file_path)
            self.log("模型加载成功")
        except Exception as e:
            messagebox.showerror("错误", str(e))

    def load_train(self):
        file_path = filedialog.askopenfilename(title="选择训练数据", filetypes=[("Excel files", "*.xlsx")])
        if not file_path:
            return
        try:
            df = pd.read_excel(file_path, engine='openpyxl')
            self.X_train = df.iloc[:, 1:]  # 第一列是目标
            self.feature_names = self.X_train.columns.tolist()
            self.log(f"训练数据加载成功，{len(self.X_train)} 样本，{len(self.feature_names)} 特征")
        except Exception as e:
            messagebox.showerror("错误", str(e))

    def load_test(self):
        file_path = filedialog.askopenfilename(title="选择测试数据", filetypes=[("Excel files", "*.xlsx")])
        if not file_path:
            return
        try:
            df = pd.read_excel(file_path, engine='openpyxl')
            self.X_test = df.iloc[:, 1:]
            self.log(f"测试数据加载成功，{len(self.X_test)} 样本")
        except Exception as e:
            messagebox.showerror("错误", str(e))

    def shap_summary(self):
        if self.model is None:
            messagebox.showwarning("警告", "请先加载模型")
            return
        if self.X_test is None:
            messagebox.showwarning("警告", "请先加载测试数据")
            return
        self.log("正在计算SHAP值（可能较慢）...")
        try:
            # 使用TreeExplainer（如果模型是树模型）或KernelExplainer
            if hasattr(self.model, 'get_booster'):  # XGBoost
                explainer = shap.TreeExplainer(self.model)
            elif hasattr(self.model, 'estimators_'):  # RandomForest
                explainer = shap.TreeExplainer(self.model)
            else:
                # 使用KernelExplainer，需要采样
                background = shap.sample(self.X_train, 100) if self.X_train is not None else shap.sample(self.X_test, 100)
                explainer = shap.KernelExplainer(self.model.predict, background)
            shap_values = explainer.shap_values(self.X_test)
            # 绘制概要图
            shap.summary_plot(shap_values, self.X_test, feature_names=self.feature_names, show=False)
            plt.title("SHAP特征重要性概要图")
            plt.tight_layout()
            plt.show()
            self.log("SHAP概要图已显示")
        except Exception as e:
            messagebox.showerror("错误", f"SHAP计算失败: {e}")

    def shap_dependence(self):
        if self.model is None or self.X_test is None:
            messagebox.showwarning("警告", "请先加载模型和测试数据")
            return
        # 弹出窗口选择特征
        if not self.feature_names:
            self.feature_names = self.X_test.columns.tolist()
        feat_dialog = tk.Toplevel()
        feat_dialog.title("选择特征")
        ttk.Label(feat_dialog, text="选择要绘制依赖图的特征:").pack(pady=5)
        combo = ttk.Combobox(feat_dialog, values=self.feature_names, state='readonly')
        combo.pack(pady=5)
        def on_ok():
            feat = combo.get()
            if not feat:
                return
            feat_dialog.destroy()
            # 计算SHAP并绘制依赖图
            try:
                if hasattr(self.model, 'get_booster'):
                    explainer = shap.TreeExplainer(self.model)
                elif hasattr(self.model, 'estimators_'):
                    explainer = shap.TreeExplainer(self.model)
                else:
                    background = shap.sample(self.X_train, 100) if self.X_train is not None else shap.sample(self.X_test, 100)
                    explainer = shap.KernelExplainer(self.model.predict, background)
                shap_values = explainer.shap_values(self.X_test)
                shap.dependence_plot(feat, shap_values, self.X_test, show=False)
                plt.title(f"SHAP依赖图: {feat}")
                plt.tight_layout()
                plt.show()
                self.log(f"已显示 {feat} 的依赖图")
            except Exception as e:
                messagebox.showerror("错误", f"SHAP计算失败: {e}")
        ttk.Button(feat_dialog, text="确定", command=on_ok).pack(pady=5)

    def single_explanation(self):
        if self.model is None or self.X_test is None:
            messagebox.showwarning("警告", "请先加载模型和测试数据")
            return
        # 选择样本索引
        idx_dialog = tk.Toplevel()
        idx_dialog.title("选择样本")
        ttk.Label(idx_dialog, text=f"输入样本索引（0-{len(self.X_test)-1}）:").pack(pady=5)
        entry = ttk.Entry(idx_dialog)
        entry.pack(pady=5)
        def on_ok():
            try:
                idx = int(entry.get())
                if idx < 0 or idx >= len(self.X_test):
                    raise ValueError
            except:
                messagebox.showerror("错误", "无效索引")
                return
            idx_dialog.destroy()
            # 计算SHAP
            try:
                if hasattr(self.model, 'get_booster'):
                    explainer = shap.TreeExplainer(self.model)
                elif hasattr(self.model, 'estimators_'):
                    explainer = shap.TreeExplainer(self.model)
                else:
                    background = shap.sample(self.X_train, 100) if self.X_train is not None else shap.sample(self.X_test, 100)
                    explainer = shap.KernelExplainer(self.model.predict, background)
                shap_values = explainer.shap_values(self.X_test.iloc[[idx]])
                # 绘制瀑布图
                shap.waterfall_plot(shap.Explanation(values=shap_values[0],
                                                     base_values=explainer.expected_value,
                                                     data=self.X_test.iloc[idx],
                                                     feature_names=self.feature_names), show=False)
                plt.title(f"样本 {idx} 的SHAP解释")
                plt.tight_layout()
                plt.show()
                self.log(f"已显示样本 {idx} 的解释图")
            except Exception as e:
                messagebox.showerror("错误", f"SHAP计算失败: {e}")
        ttk.Button(idx_dialog, text="确定", command=on_ok).pack(pady=5)