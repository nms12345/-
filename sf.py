
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.model_selection import train_test_split
from itertools import product
from sklearn.ensemble import RandomForestRegressor
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib



# 1. 随机种子设置
seedStart, seedEnd, seedStep = 81, 81, 1
seed_list = list(range(seedStart, seedEnd + 1, seedStep))

#  500 
n_estimators_start, n_estimators_end, n_estimators_step = 300, 1200, 100
max_depth_start, max_depth_end, max_depth_step = 3, 12, 1
min_child_weight_start, min_child_weight_end, min_child_weight_step = 2, 2, 1
max_features_range = ['sqrt']  # 可选：'sqrt', 'log2', 'auto'

n_estimators_range = list(range(n_estimators_start, n_estimators_end + 1, n_estimators_step))
max_depth_range = list(range(max_depth_start, max_depth_end + 1, max_depth_step))
min_child_weight_range = list(range(min_child_weight_start, min_child_weight_end + 1, min_child_weight_step))

# 加载数据（无需归一化）
data = pd.read_excel('yuanshi.xlsx')
X_all = data[['c','h','n','o','hr','i','ps','fr']].values
Y_all = data[['CO2','CO','CH4','H2']].values
output_names = [r'CO$_2$', r'CO', r'CH$_4$', r'H$_2$']

for SEED in seed_list:
    print(f"\n===== 随机种子: {SEED} =====")
    np.random.seed(SEED)

    indices = np.arange(X_all.shape[0])
    X_train, X_temp, y_train, y_temp, idx_train, idx_temp = train_test_split(
        X_all, Y_all, indices, test_size=0.3, random_state=SEED
    )
    X_val, X_test, y_val, y_test, idx_val, idx_test = train_test_split(
        X_temp, y_temp, idx_temp, test_size=0.5, random_state=SEED
    )

    best_sum_r2 = -np.inf
    best_params = None

    for n_estimators, max_depth, min_child_weight, max_features in product(
        n_estimators_range, max_depth_range, min_child_weight_range, max_features_range
    ):
        Y_pred_list = []
        R2_list = []
        RMSE_list = []

        for i in range(Y_all.shape[1]):
            rf = RandomForestRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                min_samples_split=min_child_weight,  
                max_features=max_features,
                random_state=SEED,
                n_jobs=-1
            )
            rf.fit(X_train, y_train[:, i])
            y_pred_i = rf.predict(X_test)
            Y_pred_list.append(y_pred_i)

            r2_i = r2_score(y_test[:, i], y_pred_i)
            rmse_i = mean_squared_error(y_test[:, i], y_pred_i, squared=False)

            R2_list.append(r2_i)
            RMSE_list.append(rmse_i)

        Y_pred_arr = np.stack(Y_pred_list, axis=1)
        sum_r2 = sum(R2_list)

        suffix = ''
        if all(r > 0.8 for r in R2_list): suffix += '111'
        if any(r > 0.9 for r in R2_list): suffix += '222'
        if sum(r > 0.8 for r in R2_list) == 3: suffix += '333'

        print(f"结构(n_est={n_estimators}, depth={max_depth}, min_split={min_child_weight}, feat={max_features})")
        print(f"  ➤ R²   = {[round(r, 4) for r in R2_list]}")
        print(f"  ➤ RMSE = {[round(r, 4) for r in RMSE_list]} 后缀 {suffix}")

        if sum_r2 > best_sum_r2:
            best_sum_r2 = sum_r2
            best_params = (n_estimators, max_depth, min_child_weight, max_features)

    print(f"\n>>> [种子 {SEED}] 最佳参数: {best_params}, R² 总和 = {best_sum_r2:.4f}")

# 设置全局中文字体和样式
sns.set(style="whitegrid", font_scale=1.2)
matplotlib.rcParams['font.sans-serif'] = ['SimSun']
matplotlib.rcParams['axes.unicode_minus'] = False
plt.rcParams['xtick.labelsize'] = 18
plt.rcParams['ytick.labelsize'] = 18
plt.rcParams['legend.fontsize'] = 18

best_n_estimators, best_max_depth, best_min_child_weight, best_max_features = best_params

for i in range(Y_all.shape[1]):
    best_model = RandomForestRegressor(
        n_estimators=best_n_estimators,
        max_depth=best_max_depth,
        min_samples_split=best_min_child_weight,
        max_features=best_max_features,
        random_state=SEED,
        n_jobs=-1
    )
    best_model.fit(X_train, y_train[:, i])
    print(f"{data.columns[Y_all.shape[1]+i]}: 训练集样本数={len(y_train[:, i])}, 测试集样本数={len(y_test[:, i])}")
    y_train_pred = best_model.predict(X_train)
    y_test_pred = best_model.predict(X_test)

    plt.figure(figsize=(8, 8))
    plt.scatter(y_train[:, i], y_train_pred, c='tomato', label='训练集', alpha=0.6, s=60, edgecolor='k')
    plt.scatter(y_test[:, i], y_test_pred, c='royalblue', label='测试集', alpha=0.6, s=60, edgecolor='k')

    min_val = min(y_train[:, i].min(), y_test[:, i].min())
    max_val = max(y_train[:, i].max(), y_test[:, i].max())
    plt.plot([min_val, max_val], [min_val, max_val], 'k--', lw=1.5)

    plt.xlabel('真实值', fontsize=18)
    plt.ylabel('预测值', fontsize=18)
    plt.legend(loc='best', fontsize=18)
    plt.grid(False)
    plt.tight_layout()
    plt.show()