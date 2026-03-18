import pandas as pd

# ==========================================
# 0. 設定
# ==========================================
ENC = "utf-8-sig"
IN_CSV = "debug_02_after_state_fix.csv"
OUT_CSV = "debug_03_after_trim.csv"

# 第 71701 筆資料（1-based）
CUT_NTH_ROW = 71701

# ==========================================
# 1. 讀取資料
# ==========================================
print("讀取資料...")
df = pd.read_csv(IN_CSV, encoding=ENC)

print("原始資料筆數（不含欄位名稱）：", len(df))

# ==========================================
# 2. 只做排序（保護性，避免順序亂）
# ==========================================
if "時間" not in df.columns:
    raise RuntimeError("找不到「時間」欄位")

df["時間"] = pd.to_datetime(df["時間"], errors="coerce")
df = df[df["時間"].notna()].copy()
df = df.sort_values("時間").reset_index(drop=True)

print("排序後資料筆數：", len(df))
print("排序後第一筆時間：", df.iloc[0]["時間"])

# ==========================================
# 3. 切掉前 71700 筆，只保留第 71701 筆以後
# ==========================================
start_idx = CUT_NTH_ROW - 1  # 轉成 0-based

if start_idx >= len(df):
    raise RuntimeError("CUT_NTH_ROW 超過資料總筆數")

df_trim = df.iloc[start_idx:].copy()

print(f"保留從第 {CUT_NTH_ROW} 筆資料開始")
print("切完後資料筆數：", len(df_trim))
print("切完後第一筆時間：", df_trim.iloc[0]["時間"])

# ==========================================
# 4. 輸出
# ==========================================
df_trim.to_csv(OUT_CSV, index=False, encoding=ENC)
print("已輸出：", OUT_CSV)
