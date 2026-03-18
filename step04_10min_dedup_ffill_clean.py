import pandas as pd
import numpy as np

ENC = "utf-8-sig"
IN_CSV = "debug_03_after_trim.csv"
OUT_CSV = "debug_04_after_fill.csv"
OUT_DROPPED = "debug_04_dropped_not_10min_or_dup.csv"

print("讀取資料...")
df = pd.read_csv(IN_CSV, encoding=ENC)
print("原始資料筆數：", len(df))

# -------------------------------------------------
# 0) 時間處理 + 排序
# -------------------------------------------------
if "時間" not in df.columns:
    raise RuntimeError("找不到欄位：時間")

df["時間"] = pd.to_datetime(df["時間"], errors="coerce")
df = df[df["時間"].notna()].copy()
df = df.sort_values("時間").reset_index(drop=True)

# -------------------------------------------------
# 1) 只保留 10 分鐘點
# -------------------------------------------------
valid_minutes = {0, 10, 20, 30, 40, 50}
mask_10min = df["時間"].dt.minute.isin(valid_minutes)

df_dropped_not_10min = df[~mask_10min].copy()
df = df[mask_10min].copy()

print("10分鐘點筆數：", len(df))
print("非10分鐘被刪除筆數：", len(df_dropped_not_10min))

# -------------------------------------------------
# 2) null-like → NaN（全欄位）
# -------------------------------------------------
null_like = ["NULL", "null", "Null", "", " ", "-", "NaN", "nan"]
df = df.replace(null_like, np.nan)

# -------------------------------------------------
# 3) 同一時間若有多筆 → 取 null 較少那筆
# -------------------------------------------------
df["_non_na_cnt"] = df.notna().sum(axis=1)
df["_orig_idx"] = np.arange(len(df))  # tie-break：保留較後寫入

df = df.sort_values(
    ["時間", "_non_na_cnt", "_orig_idx"],
    ascending=[True, False, False]
)

df_dropped_dup = df[df.duplicated(subset=["時間"], keep="first")].copy()
df = df.drop_duplicates(subset=["時間"], keep="first").copy()

df = df.drop(columns=["_non_na_cnt", "_orig_idx"])

print("同時間去重後筆數：", len(df))
print("因重複時間被刪除筆數：", len(df_dropped_dup))

# -------------------------------------------------
# 4) 全欄位補值（不刪資料）
# -------------------------------------------------
exclude_cols = {"時間"}  # 時間不補
fill_cols = [c for c in df.columns if c not in exclude_cols]

# 轉數值（非數字會變 NaN，再補）
for c in fill_cols:
    df[c] = pd.to_numeric(df[c], errors="coerce")

# 時序補值：前向 → 後向（補開頭）
df[fill_cols] = df[fill_cols].ffill().bfill()

# -------------------------------------------------
# 5) 輸出
# -------------------------------------------------
df.to_csv(OUT_CSV, index=False, encoding=ENC)

# 被刪除的資料（只來自你定義的兩種情況）
df_dropped = pd.concat(
    [df_dropped_not_10min, df_dropped_dup],
    ignore_index=True
)
df_dropped.to_csv(OUT_DROPPED, index=False, encoding=ENC)

print("已輸出（保留）：", OUT_CSV)
print("已輸出（刪除）：", OUT_DROPPED)
