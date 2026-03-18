import pandas as pd
import numpy as np

# ==========================================
# 0. 設定檔案路徑
# ==========================================
ENC = "utf-8-sig"
IN_CSV = "debug_04_after_fill.csv"
OUT_CSV = "debug_05_model_ready_data.csv"

print("讀取已補齊的全欄位資料...")
df = pd.read_csv(IN_CSV, encoding=ENC)

# 確保時間欄位格式正確
df["時間"] = pd.to_datetime(df["時間"])

# ==========================================
# 1. 萃取時間特徵 (幫助 AI 學習季節與作息)
# ==========================================
print("正在萃取時間特徵...")
df["Month"] = df["時間"].dt.month         # 1~12月 (季節效應)
df["Hour"] = df["時間"].dt.hour           # 0~23時 (日夜溫差與作息)
df["Minute"] = df["時間"].dt.minute       # 0, 10, 20... (微觀變化)
df["DayOfWeek"] = df["時間"].dt.dayofweek # 0=週一, 6=週日 (平假日效應)

# ==========================================
# 2. 建立預測目標 (Y 值：系統總耗電量)
# ==========================================
print("正在計算系統總耗電量 (Total_KW)...")
# 找出所有水塔與水泵的欄位名稱
tower_cols = [f"冷卻水塔{i}_KW" for i in range(1, 6)]
pump_cols = [f"冷卻水泵{i}_KW" for i in range(1, 4)]

# 總耗電 = 冰機(運轉中的那台) + 所有水塔 + 所有水泵
df["Total_KW"] = df["冰水主機功率_KW"] + df[tower_cols].sum(axis=1) + df[pump_cols].sum(axis=1)

# ==========================================
# 3. 注入熱力學靈魂 (最強 X 值：實際冷房負載 RT)
# ==========================================
print("正在計算實際冷房負載 (System_RT)...")

# 公式：流量(CMH) * (回水溫 - 出水溫) * 1000 / 3024
# 巧妙運用狀態欄位 (0或1)：當主機沒開時，乘上狀態 0 就會自動歸零，不用寫複雜的 if-else
df["CH1A_RT"] = df["CH1A_狀態"] * (df["CH1A_冰水流量"] * (df["CH1A_冰水回水溫度"] - df["CH1A_冰水出水溫度"]) * 1000 / 3024)
df["CH2A_RT"] = df["CH2A_狀態"] * (df["CH2A_冰水流量"] * (df["CH2A_冰水回水溫度"] - df["CH2A_冰水出水溫度"]) * 1000 / 3024)

# 系統總負載：因為只有一台會開，直接相加即可。
# .clip(lower=0) 是一種保護機制，避免感測器誤差導致算出負的冷房能力
df["System_RT"] = (df["CH1A_RT"] + df["CH2A_RT"]).clip(lower=0)

# ==========================================
# 4. 系統效率指標 (供後續分析或替代預測目標使用)
# ==========================================
# 避免分母為 0 (當機器都沒開、RT=0 的時候)，給予一個空值 NaN 避免報錯
df["System_Efficiency_kW_per_RT"] = np.where(df["System_RT"] > 0, df["Total_KW"] / df["System_RT"], np.nan)

# ==========================================
# 5. 輸出黃金數據集
# ==========================================
# 把中間計算過程的暫存欄位清掉，保持資料整潔
df = df.drop(columns=["CH1A_RT", "CH2A_RT"])

df.to_csv(OUT_CSV, index=False, encoding=ENC)
print("-" * 30)
print(f"✅ 處理完成！已輸出黃金數據集：{OUT_CSV}")
print(f"資料筆數：{len(df)} 筆")
print(f"現在你擁有 Total_KW (目標 Y) 與 System_RT (最強特徵 X) 了！")