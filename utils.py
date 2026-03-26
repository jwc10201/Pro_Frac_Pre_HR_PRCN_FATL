# -*- coding: utf-8 -*-
"""
通用工具函数模块
"""
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

def load_data(file_path):
    """加载Excel文件，假设目标变量在第一列"""
    try:
        df = pd.read_excel(file_path, engine='openpyxl')
        # 目标变量在第一列
        target = df.iloc[:, 0]
        features = df.iloc[:, 1:]
        return features, target, df
    except Exception as e:
        raise Exception(f"数据加载失败: {e}")

def save_data(df, file_path):
    """保存DataFrame为Excel文件"""
    try:
        df.to_excel(file_path, index=False, engine='openpyxl')
        return True
    except Exception as e:
        raise Exception(f"数据保存失败: {e}")

def check_missing(df, threshold=0.2):
    """检查缺失率，返回缺失率超过阈值的列名列表"""
    missing_ratio = df.isnull().mean()
    high_missing_cols = missing_ratio[missing_ratio > threshold].index.tolist()
    return high_missing_cols

def impute_missing(df, categorical_cols=None, numerical_cols=None):
    """缺失值插补：类别用众数，数值用随机森林回归"""
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.impute import SimpleImputer

    df_imputed = df.copy()
    if categorical_cols:
        for col in categorical_cols:
            if df_imputed[col].isnull().any():
                mode_val = df_imputed[col].mode()[0]
                df_imputed[col].fillna(mode_val, inplace=True)

    if numerical_cols:
        for col in numerical_cols:
            if df_imputed[col].isnull().any():
                # 使用随机森林回归预测缺失值
                non_missing = df_imputed[df_imputed[col].notnull()]
                missing = df_imputed[df_imputed[col].isnull()]
                if len(non_missing) > 0:
                    X_train = non_missing.drop(columns=[col])
                    y_train = non_missing[col]
                    X_test = missing.drop(columns=[col])
                    # 简单处理：仅使用数值列
                    X_train_num = X_train.select_dtypes(include=[np.number])
                    X_test_num = X_test.select_dtypes(include=[np.number])
                    if X_train_num.shape[1] > 0:
                        rf = RandomForestRegressor(n_estimators=50, random_state=42)
                        rf.fit(X_train_num, y_train)
                        preds = rf.predict(X_test_num)
                        df_imputed.loc[df_imputed[col].isnull(), col] = preds
                    else:
                        # 无其他数值特征，用均值填充
                        df_imputed[col].fillna(df_imputed[col].mean(), inplace=True)
                else:
                    df_imputed[col].fillna(df_imputed[col].mean(), inplace=True)
    return df_imputed

def standardize_features(X_train, X_test, columns):
    """标准化"""
    scaler = StandardScaler()
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    X_train_scaled[columns] = scaler.fit_transform(X_train[columns])
    X_test_scaled[columns] = scaler.transform(X_test[columns])
    return X_train_scaled, X_test_scaled, scaler

def encode_categorical(X_train, X_test, categorical_cols):
    """One-hot编码"""
    from sklearn.preprocessing import OneHotEncoder

    encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
    # 编码训练集
    encoded_train = encoder.fit_transform(X_train[categorical_cols])
    encoded_test = encoder.transform(X_test[categorical_cols])
    # 生成列名
    feature_names = encoder.get_feature_names_out(categorical_cols)
    # 创建DataFrame
    df_encoded_train = pd.DataFrame(encoded_train, columns=feature_names, index=X_train.index)
    df_encoded_test = pd.DataFrame(encoded_test, columns=feature_names, index=X_test.index)
    # 删除原始列并拼接
    X_train_enc = X_train.drop(columns=categorical_cols)
    X_test_enc = X_test.drop(columns=categorical_cols)
    X_train_enc = pd.concat([X_train_enc, df_encoded_train], axis=1)
    X_test_enc = pd.concat([X_test_enc, df_encoded_test], axis=1)
    return X_train_enc, X_test_enc, encoder

def split_temporal_data(X, y, date_col, test_size=0.2):
    """按时间划分数据集（假设日期已排序）"""
    # 如果未排序，先排序
    if not X[date_col].is_monotonic_increasing:
        sorted_idx = X[date_col].sort_values().index
        X = X.loc[sorted_idx]
        y = y.loc[sorted_idx]
    split_idx = int(len(X) * (1 - test_size))
    X_train = X.iloc[:split_idx]
    X_test = X.iloc[split_idx:]
    y_train = y.iloc[:split_idx]
    y_test = y.iloc[split_idx:]
    return X_train, X_test, y_train, y_test

def compute_rmse(y_true, y_pred):
    return np.sqrt(np.mean((y_true - y_pred)**2))

def compute_r2(y_true, y_pred):
    from sklearn.metrics import r2_score
    return r2_score(y_true, y_pred)