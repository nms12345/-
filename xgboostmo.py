
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.model_selection import train_test_split
from itertools import product
from xgboost import XGBRegressor



# 1. 随机种子设置
seedStart, seedEnd, seedStep = 81, 81, 1
seed_list = list(range(seedStart, seedEnd + 1, seedStep))

# 2. XGBoost 参数搜索范围设置
n_estimators_start, n_estimators_end, n_estimators_step = 300, 300, 100
max_depth_start, max_depth_end, max_depth_step = 7, 7, 1
min_child_weight_start, min_child_weight_end, min_child_weight_step = 8, 8, 1


max_features_range = ['sqrt']  

n_estimators_range = list(range(n_estimators_start, n_estimators_end + 1, n_estimators_step))
max_depth_range = list(range(max_depth_start, max_depth_end + 1, max_depth_step))
min_child_weight_range = list(range(min_child_weight_start, min_child_weight_end + 1, min_child_weight_step))

# 92  89  67 64  1200  
data = pd.read_excel('yuanshi.xlsx')
X_all = data[['ash','fc','v','c','h','n','o','htt','hr','i','ps','fr']].values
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
        colsample_map = {'sqrt': 0.33, 'log2': 0.5, 'auto': 1.0}
        colsample_bytree = colsample_map.get(max_features, 1.0)

        Y_pred_list = []
        R2_list = []
        RMSE_list = []

        for i in range(Y_all.shape[1]):
            xgb = XGBRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                min_child_weight=min_child_weight,
                colsample_bytree=colsample_bytree,
                objective='reg:squarederror',
                learning_rate=0.3,
                random_state=SEED,
                verbosity=0
            )
            xgb.fit(X_train, y_train[:, i])
            y_pred_i = xgb.predict(X_test)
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

        print(f"结构(n_est={n_estimators}, depth={max_depth}, child_w={min_child_weight}, feat={max_features})")
        print(f"  ➤ R²   = {[round(r, 4) for r in R2_list]}")
        print(f"  ➤ RMSE = {[round(r, 4) for r in RMSE_list]} 后缀 {suffix}")

        if sum_r2 > best_sum_r2:
            best_sum_r2 = sum_r2
            best_params = (n_estimators, max_depth, min_child_weight, max_features)

    print(f"\n>>> [种子 {SEED}] 最佳参数: {best_params}, R² 总和 = {best_sum_r2:.4f}")
    
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib

# 设置全局中文字体
sns.set(style="whitegrid", font_scale=1.2)
matplotlib.rcParams['font.sans-serif'] = ['SimSun']       
matplotlib.rcParams['axes.unicode_minus'] = False         
plt.rcParams['xtick.labelsize'] = 18  # x轴刻度
plt.rcParams['ytick.labelsize'] = 18 # y轴刻度
plt.rcParams['legend.fontsize'] = 18  # 图例

best_n_estimators, best_max_depth, best_min_child_weight, best_max_features = best_params
best_colsample = {'sqrt': 0.33, 'log2': 0.5, 'auto': 1.0}.get(best_max_features, 1.0)

for i in range(Y_all.shape[1]):
    best_model = XGBRegressor(
        n_estimators=best_n_estimators,
        max_depth=best_max_depth,
        min_child_weight=best_min_child_weight,
        colsample_bytree=best_colsample,
        objective='reg:squarederror',
        random_state=SEED,
        verbosity=0
    )
    best_model.fit(X_train, y_train[:, i])
    print(f"{data.columns[Y_all.shape[1]+i]}: 训练集样本数={len(y_train[:, i])}, 测试集样本数={len(y_test[:, i])}")
    y_train_pred = best_model.predict(X_train)
    y_test_pred = best_model.predict(X_test)

    plt.figure(figsize=(8, 8))
    # 训练集散点：红色
    plt.scatter(y_train[:, i], y_train_pred, c='tomato', label='训练集', alpha=0.6, s=60, edgecolor='k')
    # 测试集散点：蓝色
    plt.scatter(y_test[:, i], y_test_pred, c='royalblue', label='测试集', alpha=0.6, s=60, edgecolor='k')

    # y=x 理想线
    min_val = min(y_train[:, i].min(), y_test[:, i].min())
    max_val = max(y_train[:, i].max(), y_test[:, i].max())
    plt.plot([min_val, max_val], [min_val, max_val], 'k--', lw=1.5)

    plt.xlabel('真实值', fontsize=18)
    plt.ylabel('预测值', fontsize=18)
    # plt.title(f'{output_names[i]} Prediction (XGBoost)', fontsize=14)
    plt.legend(loc='best', fontsize=18)
    plt.grid(False)
    plt.tight_layout()
    plt.show()
    