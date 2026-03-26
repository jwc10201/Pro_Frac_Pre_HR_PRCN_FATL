# -*- coding: utf-8 -*-
"""
主程序入口：创建选项卡界面，集成各模块
"""
import tkinter as tk
from tkinter import ttk

from data_preprocessing import DataPreprocessingApp
from feature_engineering import FeatureEngineeringApp
from model_training import ModelTrainingApp
from fatl_transfer import FATLTransferApp          # 新增导入
from shap_analysis import ShapAnalysisApp

class MainApp:
    def __init__(self, root):
        self.root = root
        self.root.title("大庆油田SN1开发区化学驱采油井压裂智能预测分析平台")
        self.root.geometry("1000x700")

        # 创建笔记本（选项卡）
        self.notebook = ttk.Notebook(root)
        self.notebook.pack(fill=tk.BOTH, expand=True)

        # 添加各个模块的选项卡
        self.preprocess_frame = ttk.Frame(self.notebook)
        self.feature_frame = ttk.Frame(self.notebook)
        self.train_frame = ttk.Frame(self.notebook)
        self.fatl_frame = ttk.Frame(self.notebook)  
        self.shap_frame = ttk.Frame(self.notebook)

        self.notebook.add(self.preprocess_frame, text="数据预处理")
        self.notebook.add(self.feature_frame, text="特征工程")
        self.notebook.add(self.train_frame, text="模型训练")
        self.notebook.add(self.fatl_frame, text="迁移学习（少样本新区块）")  
        self.notebook.add(self.shap_frame, text="SHAP分析")

        # 初始化各个模块
        self.data_prep = DataPreprocessingApp(self.preprocess_frame)
        self.feature_eng = FeatureEngineeringApp(self.feature_frame)
        self.model_train = ModelTrainingApp(self.train_frame)
        self.fatl = FATLTransferApp(self.fatl_frame)   
        self.shap_analysis = ShapAnalysisApp(self.shap_frame)

if __name__ == "__main__":
    root = tk.Tk()
    app = MainApp(root)
    root.mainloop()