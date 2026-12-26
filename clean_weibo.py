import pandas as pd
import glob
import re
import jieba

# =========================
# 1. 读取多个微博 CSV
# =========================
weibo_path = "raw/weibo/*.csv"
weibo_files = glob.glob(weibo_path)

print("找到微博文件数：", len(weibo_files))
print(weibo_files)

df_list = []

for file in weibo_files:
    df = pd.read_csv(file)

    # Index(['用户名', '评论内容'], dtype='object')
    df = df[["评论内容"]].copy()
    df.rename(columns={"评论内容": "text"}, inplace=True)
    df["platform"] = "weibo"

    df_list.append(df)

df_weibo = pd.concat(df_list, ignore_index=True)

print("微博评论总数：", len(df_weibo))

# =========================
# 2. 清洗函数
# =========================
def clean_text(text):
    text = str(text)
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^\u4e00-\u9fa5]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

df_weibo["clean_text"] = df_weibo["text"].apply(clean_text)

# =========================
# 3. 分词
# =========================
df_weibo["cut_text"] = df_weibo["clean_text"].apply(
    lambda x: " ".join(jieba.cut(x))
)

# =========================
# 4. 去空 & 去重（关键）
# =========================
df_weibo.replace("", pd.NA, inplace=True)
df_weibo.dropna(subset=["cut_text"], inplace=True)
df_weibo.drop_duplicates(subset=["cut_text"], inplace=True)

print("清洗后微博评论数：", len(df_weibo))

# =========================
# 5. 导出
# =========================
df_weibo.to_csv(
    "weibo_clean_all.csv",
    index=False,
    encoding="utf-8-sig"
)

print("微博清洗合并完成，已保存 weibo_clean_all.csv")