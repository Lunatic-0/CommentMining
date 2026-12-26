import pandas as pd
import glob
import re
import jieba
import os

# =========================
# 0. 参数配置
# =========================
DATA_DIR = "raw/bilibili"
OUTPUT_FILE = "bilibili_all_clean.csv"

# =========================
# 1. 批量读取 JSON 文件
# =========================
json_files = glob.glob(os.path.join(DATA_DIR, "*.json"))

if len(json_files) == 0:
    raise FileNotFoundError("未找到任何 B 站 JSON 文件")

print("发现 JSON 文件数：", len(json_files))

df_list = []

for file in json_files:
    try:
        df = pd.read_json(file)
        df["source_file"] = os.path.basename(file)
        df_list.append(df)
        print("已读取：", file, "行数：", len(df))
    except Exception as e:
        print("读取失败：", file, e)

df_bili = pd.concat(df_list, ignore_index=True)
print("合并后总行数：", len(df_bili))
print("字段列表：", df_bili.columns.tolist())

# =========================
# 2. 自动识别可用文本字段
# =========================
candidate_text_cols = [
    "content",          # 主评论
    "reply_content",    # 回复评论
    "message",
    "text"
]

text_cols = [c for c in candidate_text_cols if c in df_bili.columns]

if len(text_cols) == 0:
    raise ValueError("未发现任何可用于清洗的文本字段")

print("用于清洗的文本字段：", text_cols)

# =========================
# 3. 去重 & 去空
# =========================
df_bili.drop_duplicates(inplace=True)
df_bili.dropna(subset=text_cols, how="all", inplace=True)
print("去重去空后行数：", len(df_bili))

# =========================
# 4. 文本清洗函数
# =========================
def clean_text(text):
    text = str(text)
    text = re.sub(r"http\S+", "", text)                  # 去链接
    text = re.sub(r"[^\u4e00-\u9fa5A-Za-z]", " ", text)  # 中英文保留
    text = re.sub(r"\s+", " ", text).strip()
    return text

# =========================
# 5. 分字段清洗
# =========================
for col in text_cols:
    df_bili[col + "_clean"] = df_bili[col].apply(clean_text)

# =========================
# 6. 合并所有文本字段
# =========================
df_bili["merge_text"] = df_bili[[c + "_clean" for c in text_cols]].apply(
    lambda x: " ".join([i for i in x if i]),
    axis=1
)

# =========================
# 7. 分词
# =========================
df_bili["cut_text"] = df_bili["merge_text"].apply(
    lambda x: " ".join(jieba.cut(x))
)

# =========================
# 8. 导出结果
# =========================
df_bili[
    ["source_file", "merge_text", "cut_text"]
].to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)

print("清洗完成，最终样本数：", len(df_bili))
print("输出文件：", OUTPUT_FILE)