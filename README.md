# 微博与 B 站评论挖掘
数据挖掘期末项目。对两平台文本清洗、分词，使用词典生成弱标签，比较逻辑回归与线性 SVM，探索情感词与 LDA 主题。

## 快速运行
在项目根目录执行 python -m pip install -r requirements.txt，再运行 python demo.py。两个 CSV 是合成样例，不代表真实用户观点。演示脚本为公开版新增，过滤词典无法判定的样本，在划分训练集之后拟合 TF-IDF。指标仅反映对词典规则的拟合，不能作为真实情感识别准确率。

## 原始课程代码
course.ipynb 保留原分析单元顺序并清空输出。原实验依赖交互执行顺序，标签单元需先于训练执行，复现实例请使用 demo.py。clean_weibo.py 和 clean_bili.py 提取自原清洗笔记本，路径改为 raw/weibo 和 raw/bilibili，需自行准备有权处理的输入，运行会替换样例 CSV。未发布登录凭据、采集会话和个人评论。