import os
import pandas as pd
import numpy as np
import joblib  # 用來儲存模型與縮放器
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
# 🌟 新增：匯入 mean_absolute_percentage_error 用來算準確度
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error, mean_absolute_percentage_error
from sklearn.inspection import permutation_importance
import matplotlib as mpl
import matplotlib.pyplot as plt

# ==========================================
# ===== 處理圖表中文顯示 (完美備援設定) =====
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

# 建立 ANN 專屬產出資料夾
OUT_DIR = "results_ann"
os.makedirs(OUT_DIR, exist_ok=True)

# 定義產出檔案的路徑
OUT_MODEL = os.path.join(OUT_DIR, "ann_chiller_model.pkl")
OUT_SCALER = os.path.join(OUT_DIR, "ann_scaler.pkl") # 特徵縮放器必須存下來！
OUT_LOSS_PLOT = os.path.join(OUT_DIR, "ann_loss_curve.png")
OUT_IMPORTANCE_PLOT = os.path.join(OUT_DIR, "ann_feature_importance.png")

print(f"📁 產出資料將統一儲存於資料夾：[{OUT_DIR}/]")
print("讀取黃金數據集...")
df = pd.read_csv(IN_CSV, encoding=ENC)

# ==========================================
# 1. 定義特徵 (X) 與 目標 (Y)
# ==========================================
target = "Total_KW"
features = [
    "Month", "Hour", "Minute", "DayOfWeek",
    "外氣乾球溫度", "外氣濕球溫度",
    "System_RT",
    "CH1A_狀態", "CH2A_狀態",
    "CH1A_冰水出水溫度", "CH2A_冰水出水溫度",
    "冷卻水出水溫_原始"
]

model_df = df[features + [target]].dropna().reset_index(drop=True)
X = model_df[features]
y = model_df[target]

# ==========================================
# 2. 切分訓練集與測試集
# ==========================================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ==========================================
# 3. ⭐️ 類神經網路的關鍵：特徵縮放 (Standardization)
# ==========================================
print("⚖️ 正在進行特徵縮放 (StandardScaler)...")
scaler = StandardScaler()
# 只用訓練集去計算平均值與標準差，避免未來資訊外洩
X_train_scaled = scaler.fit_transform(X_train)
# 測試集跟著訓練集的比例去縮放
X_test_scaled = scaler.transform(X_test)

# ==========================================
# 4. 訓練 類神經網路 (ANN/MLP) 模型
# ==========================================
print("🧠 正在訓練 類神經網路(ANN) 模型 (這可能需要一點時間)...")
# 設定神經網路架構：2層隱藏層，分別有 64 與 32 個神經元
model = MLPRegressor(
    hidden_layer_sizes=(64, 32), 
    activation='relu',           # 啟動函數
    solver='adam',               # 最佳化演算法
    max_iter=500,                # 讓它最多讀 500 遍
    early_stopping=True,         # 如果考不到更高分就提早交卷 (防止死背)
    random_state=42
)
model.fit(X_train_scaled, y_train)

# ==========================================
# 5. 模型驗證與考試成績
# ==========================================
y_pred = model.predict(X_test_scaled)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

# 計算 MAPE 並轉換為準確度百分比
mape = mean_absolute_percentage_error(y_test, y_pred)
accuracy = (1 - mape) * 100 

print("\n📊 ANN 模型 考試成績單：")
print(f"  ▶ RMSE (誤差距離): {rmse:.2f} kW")
print(f"  ▶ R2 (解釋變異): {r2:.4f}")
print(f"  ▶ 預測準確度 (Accuracy): {accuracy:.2f} % (由 MAPE 換算)\n")

# 儲存模型與縮放器 (未來最佳化演算法兩個都需要讀取！)
joblib.dump(model, OUT_MODEL)
joblib.dump(scaler, OUT_SCALER)
print(f"✅ 模型與縮放器已儲存至 {OUT_DIR}/")

# ==========================================
# 6. 生成學術圖表 1：Loss Curve (收斂曲線)
# ==========================================
print("\n📈 正在繪製 Loss Curve (學習收斂曲線)...")
plt.figure(figsize=(8, 5))
plt.plot(model.loss_curve_, color='blue', linewidth=2)
plt.title("ANN 學習收斂曲線 (Loss Curve)", fontsize=14)
plt.xlabel("訓練回合 (Epochs)", fontsize=12)
plt.ylabel("誤差損失 (Loss)", fontsize=12)
plt.grid(True, linestyle='--', alpha=0.6)
plt.savefig(OUT_LOSS_PLOT, dpi=300, bbox_inches='tight')
print(f"✅ 收斂曲線已儲存為：{OUT_LOSS_PLOT}")

# ==========================================
# 7. 生成學術圖表 2：Permutation Feature Importance (特徵重要性)
# ==========================================
# 由於 ANN 內部是黑盒子，我們用「擾動法」來測試哪個變數最重要
print("🎨 正在計算 ANN 特徵重要性 (擾動測試法)...")
result = permutation_importance(model, X_test_scaled, y_test, n_repeats=10, random_state=42, n_jobs=-1)

# 整理成 DataFrame 並畫圖
imp_df = pd.DataFrame({'Feature': features, 'Importance': result.importances_mean})
imp_df = imp_df.sort_values(by='Importance', ascending=True) # 畫水平圖要從小排到大

plt.figure(figsize=(10, 6))
plt.barh(imp_df['Feature'], imp_df['Importance'], color='teal')
plt.xlabel("對預測準確度的貢獻 (降低的誤差)", fontsize=12)
plt.title("ANN 模型特徵重要性分析", fontsize=14)
plt.grid(axis='x', linestyle='--', alpha=0.6)
plt.savefig(OUT_IMPORTANCE_PLOT, dpi=300, bbox_inches='tight')
print(f"✅ 特徵重要性圖已儲存為：{OUT_IMPORTANCE_PLOT}")