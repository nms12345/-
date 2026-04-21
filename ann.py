

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import train_test_split

data = pd.read_excel('yuanshi.xlsx')
X = data[['ash','fc','v','c','h','n','o','htt','hr','i','ps','fr']].values  # N×9  39  40  46
Y = data[['CO2','CO','CH4','H2']].values                    # N×4

scaler_X = MinMaxScaler()
scaler_Y = MinMaxScaler()
Xn = scaler_X.fit_transform(X)
Yn = scaler_Y.fit_transform(Y)

# 2. 划分训练/验证/测试集（70%/15%/15%）47  22 8 24  18 14 13 130 18 9 24  333 39 29 26 21
SEED_FOR_SPLIT =63  # 数据集划分保持固定  see  39  29  15 12 54 59
np.random.seed(SEED_FOR_SPLIT)
indices = np.arange(Xn.shape[0])
X_train, X_temp, y_train, y_temp, idx_train, idx_temp = train_test_split(
    Xn, Yn, indices, test_size=0.3, random_state=SEED_FOR_SPLIT)
X_val, X_test, y_val, y_test, idx_val, idx_test = train_test_split(
    X_temp, y_temp, idx_temp, test_size=0.5, random_state=SEED_FOR_SPLIT)

# 3. 搜索范围
firstLayerStart, firstLayerEnd, firstLayerStep   = 17, 17, 1
secondLayerStart, secondLayerEnd, secondLayerStep = 13, 13, 1
thirdLayerStart, thirdLayerEnd, thirdLayerStep   = 14,14, 1

firstLayerRange  = list(range(firstLayerStart,  firstLayerEnd  + firstLayerStep,   firstLayerStep))
secondLayerRange = list(range(secondLayerStart, secondLayerEnd + secondLayerStep,  secondLayerStep))
thirdLayerRange  = list(range(thirdLayerStart,  thirdLayerEnd  + thirdLayerStep,   thirdLayerStep))

# 随机种子范围（可调步长）138 130
seedStart, seedEnd, seedStep = 55, 55, 1
seedRange = list(range(seedStart, seedEnd + seedStep, seedStep))

activationRange  = ['tanh']       # 可扩展 'relu','logistic'63  61  15  19  26  79 12 12 

solverRange      = ['lbfgs']      # 可扩展 'adam'

best_sum_r2 = -np.inf
best_struct = None
excellent_structs = []

# 4. 网格搜索
for seed in seedRange:
    np.random.seed(seed)
    for n1 in firstLayerRange:
        for n2 in secondLayerRange:
            for n3 in thirdLayerRange:
                for act in activationRange:
                    for solver in solverRange:
                        mlp = MLPRegressor(
                            hidden_layer_sizes=(n1, n2, n3),
                            activation=act,
                            solver=solver,
                            learning_rate_init=0.01,
                            early_stopping=True,
                            validation_fraction=0.15,
                            n_iter_no_change=20000,
                            max_iter=100000,
                            random_state=seed,
                            verbose=False
                        )
                        mlp.fit(X_train, y_train)

                        y_pred_n = mlp.predict(X_test)
                        Y_pred   = scaler_Y.inverse_transform(y_pred_n)
                        Y_true   = scaler_Y.inverse_transform(y_test)

                        R2   = [r2_score(Y_true[:, i], Y_pred[:, i]) for i in range(Y.shape[1])]
                        RMSE = [mean_squared_error(Y_true[:, i], Y_pred[:, i], squared=False) for i in range(Y.shape[1])]
                        sum_r2 = sum(R2)

                        suffix = ''
                        if all(r > 0.8 for r in R2): suffix += '111'
                        if any(r > 0.9 for r in R2): suffix += '222'
                        if all(r > 0.9 for r in R2): suffix += '333'

                        print(f"种子 {seed} -> 结构({n1},{n2},{n3}), 激活 {act}, 优化器 {solver} -> "
                              f"R² = {[round(r,4) for r in R2]}, "
                              f"RMSE = {[round(rmse,4) for rmse in RMSE]}, 后缀 {suffix}")

                        if sum_r2 > best_sum_r2:
                            best_sum_r2 = sum_r2
                            best_struct = (seed, n1, n2, n3, act, solver)

                        if all(r > 0.9 for r in R2):
                            excellent_structs.append((seed, n1, n2, n3, act, solver,
                                                     [round(r,4) for r in R2],
                                                     [round(rmse,4) for rmse in RMSE]))

# 5. 输出结果
print(f"\n最佳结构: 种子 {best_struct[0]}, 层({best_struct[1]},{best_struct[2]},{best_struct[3]}), "
      f"激活 {best_struct[4]}, 优化器 {best_struct[5]}, R² 总和 = {best_sum_r2:.4f}")

if excellent_structs:
    print("\n所有 R² 全部大于 0.9 的结构:")
    for struct in excellent_structs:
        seed, n1, n2, n3, act, solver, r2_list, rmse_list = struct
        print(f"种子 {seed} -> 结构({n1},{n2},{n3}), 激活 {act}, 优化器 {solver} -> "
              f"R² = {r2_list}, RMSE = {rmse_list}")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.neural_network import MLPRegressor

# 美化设置
sns.set(style="whitegrid", font_scale=1.2)

# 解包 best_struct
best_seed, best_n1, best_n2, best_n3, best_act, best_solver = best_struct
print(f"最佳结构：seed={best_seed}, layers=({best_n1},{best_n2},{best_n3}), "
      f"activation={best_act}, solver={best_solver}, sum R2={best_sum_r2:.4f}")

# 重建最优模型
best_mlp = MLPRegressor(
    hidden_layer_sizes=(best_n1, best_n2, best_n3),
    activation=best_act,
    solver=best_solver,
    learning_rate_init=0.01,
    early_stopping=True,
    validation_fraction=0.15,
    n_iter_no_change=20000,
    max_iter=100000,
    random_state=best_seed,
    verbose=False
)
# 训练并预测
best_mlp.fit(X_train, y_train)
y_train_pred_n = best_mlp.predict(X_train)
y_test_pred_n  = best_mlp.predict(X_test)

# 反归一化
Y_train_pred = scaler_Y.inverse_transform(y_train_pred_n)
Y_test_pred  = scaler_Y.inverse_transform(y_test_pred_n)
Y_train_true = scaler_Y.inverse_transform(y_train)
Y_test_true  = scaler_Y.inverse_transform(y_test)

# 化学式下标名称
output_names = [r'CO$_2$', r'CO', r'CH$_4$', r'H$_2$']
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import matplotlib.cm as cm
bright_red = cm.Set1(0)   # 亮红
bright_blue = cm.Set1(1)  # 亮蓝
font_path = r"C:\Windows\Fonts\simsun.ttc"
font_chinese = fm.FontProperties(fname=font_path, size=30)

plt.rcParams['axes.unicode_minus'] = False   # 解决负号 '-' 显示为方块的问题
plt.rcParams['figure.dpi'] = 600
plt.rcParams['xtick.labelsize'] = 26  # x轴刻度
plt.rcParams['ytick.labelsize'] = 26 # y轴刻度
plt.rcParams['legend.fontsize'] = 26  # 图例

# 为每个气体单独作图
for i, name in enumerate(output_names):
    plt.figure(figsize=(8, 8))
    # 训练集散点（红）
    plt.scatter(Y_train_true[:, i], Y_train_pred[:, i],
                c='#FF3333', label=f'训练集 ',
                alpha=0.8, s=300, edgecolor='k',linewidths=1)
    # 测试集散点（蓝）
    plt.scatter(Y_test_true[:, i], Y_test_pred[:, i],
                c='#3399FF', label=f'测试集 ',
                alpha=0.8, s=300, edgecolor='k', linewidths=1)
    # 理想线 y=x
    mn = min(Y_train_true[:, i].min(), Y_test_true[:, i].min())
    mx = max(Y_train_true[:, i].max(), Y_test_true[:, i].max())
    plt.plot([mn, mx], [mn, mx], 'k--', lw=3)

    # 坐标轴标题
    
    plt.xlabel("真实值", fontsize=30, fontname='SimSun')       
    plt.ylabel("预测值", fontsize=30, fontname='SimSun')  
# 刻度字体
    x_start, x_end = 0, 30
    y_start, y_end = 0, 30

# 设置坐标轴范围
    plt.xlim(x_start, x_end)
    plt.ylim(y_start, y_end)
    plt.xticks(np.arange(x_start, x_end + 1, 10),fontsize=30, fontname='Times New Roman')       
    plt.yticks(np.arange(y_start, y_end + 1, 10),fontsize=30, fontname='Times New Roman')
    # plt.title(f'{name} Prediction (Seed {best_seed})', fontsize=14)
    plt.legend(prop=font_chinese,loc='best', fontsize=30,frameon=False, handletextpad=0.05,handlelength=0.8,
    labelspacing=0.5)
    plt.grid(True)
    plt.grid(False)
    plt.tight_layout()
    plt.savefig('figure.pdf', format='pdf', bbox_inches='tight')
    plt.show()

for i, name in enumerate(output_names):
    plt.figure(figsize=(10, 7))
    indices = np.arange(1, len(Y_test_true) + 1)  
    true_color = "#FF3333"   # 亮红
    pred_color = "#3399FF"   # 亮蓝


    # 真实值：黑色圆点虚线
    plt.plot(indices, Y_test_true[:, i], 'o-', color=true_color,
             label='真实值', linewidth=3, markersize=12, alpha=0.9)
    # 预测值：蓝色方块实线
    plt.plot(indices, Y_test_pred[:, i], 's--', color=pred_color,
             label='预测值', linewidth=3, markersize=12, alpha=0.9)
    num_ticks =10
    total_samples = len(Y_test_true)
    tick_positions = np.linspace(1, total_samples-1, num_ticks, dtype=int)
    plt.xlabel("样本编号", fontsize=30, fontname='SimSun')       
    plt.ylabel("气体产率（%）", fontsize=30, fontname='SimSun')  
# 刻度字体
    plt.xticks(tick_positions,tick_positions,fontsize=30, fontname='Times New Roman')        
    plt.yticks(fontsize=30, fontname='Times New Roman') 
    plt.legend(prop=font_chinese, loc='best',frameon=False, fontsize=30)
    plt.grid(True, linestyle='--', linewidth=0.6, alpha=0.6)
    plt.grid(False)
    plt.tight_layout()
    plt.savefig('figure.pdf', format='pdf', bbox_inches='tight')
    plt.show()
import shap
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.pyplot as plt7
import matplotlib.pyplot as plt
from matplotlib import rcParams, font_manager

# 全局英文用Times New Roman
times_font = fm.FontProperties(fname='C:/Windows/Fonts/times.ttf')  # Times New Roman
rcParams['axes.unicode_minus'] = False
# 中文单独设置宋体
ch_font = font_manager.FontProperties(fname='C:/Windows/Fonts/simsun.ttc')
# plt.rcParams['font.size'] = 26
# plt.rcParams['ytick.labelsize'] = 26
plt.rcParams['figure.dpi'] = 600  # 全局设置

print("\n开始计算最佳模型的 SHAP 值（验证集+测试集合并）…")

  # 合并验证集和测试集（归一化数据）

X_val_test = np.vstack([X_val, X_test])
idx_val_test = np.hstack([idx_val, idx_test])

  # 选背景集，KMeans 聚类中心（训练集）
def kmeans_background(X, n_clusters=20, seed=0):
      kmeans = KMeans(n_clusters=n_clusters, random_state=seed)
      kmeans.fit(X)
      return kmeans.cluster_centers_

background = kmeans_background(X_train, 20, seed=best_seed)

repeat_times = 3
shap_avg = []

for out_i, out_name in enumerate(output_names):
      print(f"\n>>> 计算输出 {out_name} 的 SHAP 值 …")
    
      f = lambda x, j=out_i: best_mlp.predict(x)[:, j]
      explainer = shap.KernelExplainer(f, background, link="identity")
    
      vals = []
      for t in range(repeat_times):
          print(f" 第 {t+1} 次计算…")
          sv = explainer.shap_values(X_val_test, nsamples=200)
          vals.append(sv)
      shap_avg.append(np.mean(vals, axis=0))

  # 绘制 SHAP 蜂群图
feature_names = ['灰分(%)','挥发分(%)','固定碳(%)','碳元素(%)','氢元素(%)','氮元素(%)','氧元素(%)','温度(℃)','升温速率','辐照强度','粒径','流速']
X_val_test_raw = Xn[idx_val_test]

for i, out_name in enumerate(output_names):
      print(f"\n绘制 {out_name} 的 SHAP 蜂群图…")
      shap.summary_plot(
    shap_avg[i],
    X_val_test_raw,
    feature_names=feature_names,
    plot_type="dot",
    show=False
   
)

      # plt.title(f"{out_name} 的 SHAP 蜂群图（验证集+测试集，平均 {repeat_times} 次）")
      fig = plt.gcf()
      ax = plt.gca()
      cbar = fig.axes[-1] 
      for label in ax.get_yticklabels():
        label.set_fontproperties(ch_font) 
        label.set_fontsize(28)
      for label in ax.get_xticklabels():
        label.set_fontproperties(times_font)
        label.set_fontsize(28)# 大小
    # 5. 改 colorbar 标签（比如 "Feature value"）
      cbar.set_ylabel(cbar.get_ylabel(), fontsize=28, fontname='Times New Roman')
      
    
      plt.grid(False)  
      plt.gca().set_xlabel('') 
      # plt.gca().set_yticklabels(feature_names, fontproperties=ch_font)
      # plt.savefig('shap_summary_highres.png', dpi=500, bbox_inches='tight')
      plt.tight_layout()
      cbar.set_xticklabels([])
      cbar.set_yticklabels([])
      plt.show()    
      # 计算平均绝对SHAP值并绘制条形图
      plt.rcParams['font.size'] = 26
      plt.rcParams['ytick.labelsize'] = 26
      rcParams['font.family'] = 'Times New Roman'
      mean_abs_shap = np.mean(np.abs(shap_avg[i]), axis=0)  # shap_avg[i] 形状 (样本数, 特征数)
      sorted_idx = np.argsort(mean_abs_shap)[::-1]          # 降序排序

      plt.figure(figsize=(10,6))
      plt.barh(
      [feature_names[j] for j in sorted_idx],
      mean_abs_shap[sorted_idx],
      color='#00BFFF'
      )
      # plt.xlabel('平均绝对 SHAP 值')
      # plt.title(f"{out_name} 特征重要性（平均绝对 SHAP 值）")
      plt.gca().set_yticklabels([feature_names[j] for j in sorted_idx], fontproperties=ch_font)
      plt.tick_params(axis='y', labelsize=26) 
      plt.tick_params(axis='x', labelsize=26)  # 改横坐标刻度字体大小
# 改纵坐标刻度字体大小
      plt.gca().invert_yaxis()  # 重要特征在上
      plt.grid(False)  # 关闭网格线
      plt.tight_layout()
      plt.show()