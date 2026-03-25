import os
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_percentage_error
from sklearn.tree import plot_tree
import matplotlib as mpl
import matplotlib.pyplot as plt
import shap

# ==========================================
# ===== 處理圖表中文顯示 (使用完美備援設定) =====
# ==========================================
mpl.rcParams["font.family"] = "sans-serif"
mpl.rcParams["font.sans-serif"] = [
    "Noto Sans CJK TC",
    "Noto Sans CJK HK",
    "Noto Sans CJK SC",
    "Noto Sans CJK JP",
    "Noto Sans CJK KR",
]
mpl.rcParams["axes.unicode_minus"] = False

# ==========================================
# 0. 設定檔案路徑與建立專屬輸出資料夾
# ==========================================
ENC = "utf-8-sig"
IN_CSV = "debug_05_model_ready_data.csv"

# 建立 XGBoost 專屬產出資料夾
OUT_DIR = "results_xgboost"
os.makedirs(OUT_DIR, exist_ok=True)

# 定義產出檔案的路徑 (修改：一次定義三張瀑布圖的路徑)
OUT_MODEL = os.path.join(OUT_DIR, "xgb_chiller_model.json")
OUT_SHAP = os.path.join(OUT_DIR, "shap_summary_plot.png")
OUT_SHAP_WATERFALL_0 = os.path.join(OUT_DIR, "shap_waterfall_0.png")
OUT_SHAP_WATERFALL_1 = os.path.join(OUT_DIR, "shap_waterfall_1.png")
OUT_SHAP_WATERFALL_LAST = os.path.join(OUT_DIR, "shap_waterfall_last.png")

OUT_TREE = os.path.join(OUT_DIR, "xgb_decision_tree.png")
OUT_SHAP_RF = os.path.join(OUT_DIR, "shap_summary_plot_RF.png")
OUT_TREE_RF = os.path.join(OUT_DIR, "rf_decision_tree.png")

print(f"📁 產出資料將統一儲存於資料夾：[{OUT_DIR}/]")
print("讀取黃金數據集...")
df = pd.read_csv(IN_CSV, encoding=ENC)

# ==========================================
# 1. 定義特徵 (X) 與 目標 (Y)
# ==========================================
target = "Total_KW"

features = [
    "Month", "Hour", "Minute", "DayOfWeek", # 時間作息
    "外氣乾球溫度", "外氣濕球溫度",             # 老天爺給的氣候壓力
    "System_RT",                            # 最強特徵：大樓當下的真實冷房需求
    "CH1A_狀態", "CH2A_狀態",                 # 主機開關狀態
    "CH1A_冰水出水溫度", "CH2A_冰水出水溫度",     # AI 未來要最佳化的控制參數 (冰水)
    "冷卻水出水溫_原始"                          # AI 未來要最佳化的控制參數 (冷卻水)
]

# 過濾掉包含 NaN 的無效資料
model_df = df[features + [target]].dropna().reset_index(drop=True)

X = model_df[features]
y = model_df[target]

# ==========================================
# 2. 切分訓練集與測試集 (80% 讀書，20% 考試)
# ==========================================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"訓練集筆數: {len(X_train)}")
print(f"測試集筆數: {len(X_test)}\n")

# ==========================================
# 3. 訓練 XGBoost 模型 與 隨機森林模型
# ==========================================
print("🧠 正在訓練 XGBoost 模型...")
model = xgb.XGBRegressor(
    n_estimators=300,      
    learning_rate=0.05,    
    max_depth=6,           
    subsample=0.8,         
    random_state=42,
    n_jobs=-1              
)
model.fit(X_train, y_train)

print("🌲 正在訓練 隨機森林 (Random Forest) 模型...")
rf_model = RandomForestRegressor(
    n_estimators=100, 
    max_depth=10, 
    random_state=42, 
    n_jobs=-1
)
rf_model.fit(X_train, y_train)

# ==========================================
# 4. 模型驗證與考試成績
# ==========================================
def print_metrics(model_name, y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
   
    mape = mean_absolute_percentage_error(y_true, y_pred)
    accuracy = (1 - mape) * 100 

    print(f"📊 {model_name} 考試成績單：")
    print(f"  ▶ RMSE (誤差距離): {rmse:.2f} kW")
    print(f"  ▶ R2 (解釋變異): {r2:.4f}")
    print(f"  ▶ 預測準確度 (Accuracy): {accuracy:.2f} % (由 MAPE 換算)\n")

y_pred_xgb = model.predict(X_test)
y_pred_rf = rf_model.predict(X_test)
print_metrics("XGBoost 模型", y_test, y_pred_xgb)
print_metrics("隨機森林 模型", y_test, y_pred_rf)

# 儲存模型至專屬資料夾
model.save_model(OUT_MODEL)
print(f"\n✅ 模型已儲存為：{OUT_MODEL}")

# ==========================================
# 5. 生成 SHAP 學術級特徵分析圖
# ==========================================
print("\n🎨 正在計算 SHAP 值並繪製圖表 (這可能需要幾十秒)...")
X_sample = X_test.sample(n=1000, random_state=42)
explainer = shap.Explainer(model, X_sample)
shap_values = explainer(X_sample)

# --- 畫整體紅藍點圖 ---
plt.figure(figsize=(10, 8))
shap.summary_plot(shap_values, X_sample, show=False)
plt.savefig(OUT_SHAP, dpi=300, bbox_inches='tight')
plt.close() # 記得關掉畫布
print(f"✅ SHAP 分析圖已儲存為：{OUT_SHAP}")

# --- 畫瀑布圖：第 1 筆 (順便印出當下時間) ---
print("\n🔍 正在解析的第 1 筆資料內容 (索引 0)：")
print(X_sample.iloc[0]) # 讓終端機告訴你這是幾月幾點的資料
plt.figure(figsize=(10, 8))
shap.plots.waterfall(shap_values[0], show=False)
plt.savefig(OUT_SHAP_WATERFALL_0, dpi=300, bbox_inches='tight')
plt.close()

# --- 畫瀑布圖：第 2 筆 ---
plt.figure(figsize=(10, 8))
shap.plots.waterfall(shap_values[1], show=False)
plt.savefig(OUT_SHAP_WATERFALL_1, dpi=300, bbox_inches='tight')
plt.close()

# --- 畫瀑布圖：最後 1 筆 ---
plt.figure(figsize=(10, 8))
shap.plots.waterfall(shap_values[-1], show=False)
plt.savefig(OUT_SHAP_WATERFALL_LAST, dpi=300, bbox_inches='tight')
plt.close()

print("✅ 已成功產出三張不同時間點的瀑布圖！")

# ==========================================
# 6. 生成 XGBoost 決策樹結構圖
# ==========================================
print("\n🌳 正在繪製並儲存決策樹結構圖...")
fig, ax = plt.subplots(figsize=(30, 15))
# 修改：把 num_trees 換成 tree_idx，消除黃色警告
xgb.plot_tree(model, tree_idx=0, ax=ax)
plt.savefig(OUT_TREE, dpi=300, bbox_inches='tight')
print(f"✅ 決策樹已成功儲存為：{OUT_TREE}")

# ==========================================
# 7. (補充) 生成隨機森林的 SHAP 與 決策樹
# ==========================================
print("\n🌲 [補充] 正在處理隨機森林的圖表...")

explainer_rf = shap.Explainer(rf_model, X_sample)
shap_values_rf = explainer_rf(X_sample)

plt.figure(figsize=(10, 8))
shap.summary_plot(shap_values_rf.values, X_sample, show=False)
plt.savefig(OUT_SHAP_RF, dpi=300, bbox_inches='tight')
plt.close()
print(f"✅ 隨機森林 SHAP 圖已儲存為：{OUT_SHAP_RF}")

plt.figure(figsize=(30, 15))
plot_tree(rf_model.estimators_[0], feature_names=features, filled=True, max_depth=3)
plt.savefig(OUT_TREE_RF, dpi=300, bbox_inches='tight')
plt.close()
print(f"✅ 隨機森林決策樹已儲存為：{OUT_TREE_RF}")