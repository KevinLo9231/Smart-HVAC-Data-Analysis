import os
import pandas as pd
import numpy as np
import xgboost as xgb
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import matplotlib as mpl
import matplotlib.pyplot as plt

# ==========================================
# ===== 處理圖表中文顯示 =====
# ==========================================
mpl.rcParams["font.family"] = "sans-serif"
mpl.rcParams["font.sans-serif"] = [
    "Noto Sans CJK TC", "Noto Sans CJK HK", "Noto Sans CJK SC",
    "Noto Sans CJK JP", "Noto Sans CJK KR"
]
mpl.rcParams["axes.unicode_minus"] = False

# ==========================================
# 0. 設定檔案路徑與建立專屬資料夾
# ==========================================
ENC = "utf-8-sig"
IN_CSV = "debug_05_model_ready_data.csv"

OUT_DIR = "results_ensemble"
os.makedirs(OUT_DIR, exist_ok=True)
OUT_PLOT = os.path.join(OUT_DIR, "ensemble_comparison_plot.png")

# 準備讀取之前訓練好的兩顆大腦
XGB_MODEL_PATH = "results_xgboost/xgb_chiller_model.json"
ANN_MODEL_PATH = "results_ann/ann_chiller_model.pkl"
ANN_SCALER_PATH = "results_ann/ann_scaler.pkl"

print(f"📁 集成結果將儲存於：[{OUT_DIR}/]")

# ==========================================
# 1. 載入資料並切分 (必須與之前完全相同的切法)
# ==========================================
print("讀取黃金數據集與期末考卷 (測試集)...")
df = pd.read_csv(IN_CSV, encoding=ENC)

target = "Total_KW"
features = [
    "Month", "Hour", "Minute", "DayOfWeek",
    "外氣乾球溫度", "外氣濕球溫度", "System_RT",
    "CH1A_狀態", "CH2A_狀態",
    "CH1A_冰水出水溫度", "CH2A_冰水出水溫度", "冷卻水出水溫_原始"
]

model_df = df[features + [target]].dropna().reset_index(drop=True)
X = model_df[features]
y = model_df[target]

# 這裡的 random_state=42 確保考卷跟之前一模一樣！
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ==========================================
# 2. 喚醒 XGBoost 大腦並作答
# ==========================================
print("\n🤖 正在喚醒 XGBoost 模型...")
xgb_model = xgb.XGBRegressor()
xgb_model.load_model(XGB_MODEL_PATH)

# XGBoost 直接看原始考卷作答
pred_xgb = xgb_model.predict(X_test)

# ==========================================
# 3. 喚醒 ANN 大腦並作答
# ==========================================
print("🧠 正在喚醒 類神經網路 (ANN) 模型與縮放器...")
ann_model = joblib.load(ANN_MODEL_PATH)
ann_scaler = joblib.load(ANN_SCALER_PATH)

# ⭐️ 關鍵：ANN 必須看「縮放過」的考卷才能作答
X_test_scaled = ann_scaler.transform(X_test)
pred_ann = ann_model.predict(X_test_scaled)

# ==========================================
# 4. 融合魔法 (Ensemble Blending)
# ==========================================
print("🤝 正在融合兩位專家的預測結果 (權重 50% / 50%)...")
# 我們採用最經典、最穩健的「簡單平均法」
pred_ensemble = (pred_xgb * 0.5) + (pred_ann * 0.5)

# ==========================================
# 5. 終極成績單大比拚
# ==========================================
def print_scores(name, y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    print(f"  ▶ {name:12} | R2 分數: {r2:.4f} | RMSE: {rmse:.2f} kW")

print("\n🏆 三大模型期末考成績單比拚：")
print("-" * 50)
print_scores("XGBoost 單機", y_test, pred_xgb)
print_scores("ANN 單機", y_test, pred_ann)
print_scores("融合模型 (Ensemble)", y_test, pred_ensemble)
print("-" * 50)

# ==========================================
# 6. 生成學術圖表：局部預測曲線追蹤
# ==========================================
print("\n📈 正在繪製模型預測比較圖...")
# 為了讓圖表看得清楚，我們只隨機抽取連續的 100 筆資料來畫折線圖
plot_size = 100
start_idx = 500 # 從第 500 筆開始截取

y_test_slice = y_test.values[start_idx : start_idx + plot_size]
pred_xgb_slice = pred_xgb[start_idx : start_idx + plot_size]
pred_ann_slice = pred_ann[start_idx : start_idx + plot_size]
pred_ens_slice = pred_ensemble[start_idx : start_idx + plot_size]

plt.figure(figsize=(14, 6))
# 畫出真實答案 (粗黑線)
plt.plot(y_test_slice, label='真實耗電量 (Actual)', color='black', linewidth=3, alpha=0.7)
# 畫出三個模型的預測
plt.plot(pred_xgb_slice, label='XGBoost', color='blue', linestyle='--', alpha=0.8)
plt.plot(pred_ann_slice, label='ANN', color='green', linestyle=':', alpha=0.8)
plt.plot(pred_ens_slice, label='融合模型 (Ensemble)', color='red', linewidth=2)

plt.title("大樓總耗電量預測軌跡對比 (局部 100 筆抽樣)", fontsize=16)
plt.xlabel("時間序列樣本點", fontsize=12)
plt.ylabel("總耗電量 (Total KW)", fontsize=12)
plt.legend(fontsize=11, loc='upper right')
plt.grid(True, linestyle='--', alpha=0.5)

plt.savefig(OUT_PLOT, dpi=300, bbox_inches='tight')
print(f"✅ 預測對比圖已儲存為：{OUT_PLOT}")