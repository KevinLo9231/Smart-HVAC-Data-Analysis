import pandas as pd
import numpy as np

ENC = "utf-8-sig"
RAW_CSV = "冰機.csv"
OUT_02 = "debug_02_after_state_fix.csv"

print("讀取資料...")
df = pd.read_csv(RAW_CSV)
print("原始筆數：", len(df))

# -------------------------------------------------
# 時間處理
# -------------------------------------------------
df["時間"] = pd.to_datetime(df["時間"], errors="coerce")
df = df[df["時間"].notna()].copy()
df = df.sort_values("時間").reset_index(drop=True)
print("時間有效筆數：", len(df))

# -------------------------------------------------
# 只做：狀態欄位補值 -> 0/1
# -------------------------------------------------
state_cols = ["CH1A_狀態", "CH2A_狀態"]

null_like = ["NULL", "null", "Null", "", " ", "-", "NaN", "nan"]
df[state_cols] = df[state_cols].replace(null_like, np.nan)
df[state_cols] = df[state_cols].apply(lambda s: pd.to_numeric(s, errors="coerce"))

last_ch1 = np.nan
last_ch2 = np.nan

for i in df.index:
    raw_ch1 = df.at[i, "CH1A_狀態"]
    raw_ch2 = df.at[i, "CH2A_狀態"]

    ch1 = raw_ch1
    ch2 = raw_ch2

    # (1) NaN 延續上一筆
    if pd.isna(ch1):
        ch1 = last_ch1
    if pd.isna(ch2):
        ch2 = last_ch2

    # (2) 兩個都還是 NaN → 0/0
    if pd.isna(ch1) and pd.isna(ch2):
        ch1, ch2 = 0, 0

    # (3) 用「原始值 raw」判斷本列是否明確開機
    if raw_ch1 == 1 and pd.isna(raw_ch2):
        ch2 = 0
    if raw_ch2 == 1 and pd.isna(raw_ch1):
        ch1 = 0

    # (4) 壓成 0/1
    ch1 = 1 if ch1 == 1 else 0
    ch2 = 1 if ch2 == 1 else 0

    df.at[i, "CH1A_狀態"] = ch1
    df.at[i, "CH2A_狀態"] = ch2

    last_ch1, last_ch2 = ch1, ch2

print("\n狀態組合統計：")
print(df[state_cols].value_counts())

df.to_csv(OUT_02, index=False, encoding=ENC)
print("\n已輸出：", OUT_02)
