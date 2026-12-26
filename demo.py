#数据读取
import pandas as pd
import numpy as np

df_weibo = pd.read_csv("weibo_clean_all.csv")
df_bili = pd.read_csv("bilibili_all_clean.csv")
df_weibo = df_weibo[["cut_text"]].copy()
df_weibo["platform"] = "Weibo"

df_bili = df_bili[["cut_text"]].copy()
df_bili["platform"] = "Bilibili"
df_all = pd.concat([df_weibo, df_bili], ignore_index=True)

#处理空值
df_all["cut_text"] = df_all["cut_text"].astype(str)
df_all = df_all[df_all["cut_text"].str.strip() != ""]
df_all = df_all.dropna(subset=["cut_text"])
#构造情感标签
positive_words = ["不出戏", "喜欢", "不错", "支持", "自然", "可以"]
negative_words = ["烦", "水军", "难听", "出戏", "不行", "违和"]

def rule_sentiment(text):
    pos = sum(w in text for w in positive_words)
    neg = sum(w in text for w in negative_words)
    if pos > neg:
        return 1
    elif neg > pos:
        return 0
    else:
        return -1
df_all["sentiment"] = df_all["cut_text"].apply(rule_sentiment)
df_sent = df_all[df_all["sentiment"] != -1]
df_sent["sentiment"].value_counts()

from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report
x,t,y,v=train_test_split(df_sent.cut_text,df_sent.sentiment,test_size=.2,random_state=42,stratify=df_sent.sentiment)
for clf in [LogisticRegression(), LinearSVC()]:
    model=make_pipeline(TfidfVectorizer(),clf)
    model.fit(x,y)
    print(type(clf).__name__,classification_report(v,model.predict(t),zero_division=0))
