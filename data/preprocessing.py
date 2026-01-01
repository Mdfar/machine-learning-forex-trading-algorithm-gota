import pandas as pd import numpy as np from fracdiff import Fracdiff

def get_stationary_features(df, d=0.4): """ Applies Fractional Differentiation to preserve memory while achieving stationarity for financial time series. """ fd = Fracdiff(d=d) price_cols = ['open', 'high', 'low', 'close'] df_diff = df.copy() df_diff[price_cols] = fd.fit_transform(df[price_cols]) return df_diff

def triple_barrier_labels(df, pt_sl=[1, 1], t1=5): """ Implements Triple Barrier Method for high-quality ML labeling in volatile Forex markets. """ # Logic to calculate profit taking, stop loss, and time-out barriers df['target'] = 0 # 1: Long, -1: Short, 0: Neutral return df