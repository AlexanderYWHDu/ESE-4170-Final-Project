# 红酒质量分类报告结构

正式正文见仓库根目录的 report.tex 和 report.pdf。封面单列，成员姓名及分工由小组填写。

| 正文页 | 章节与内容 |
|---|---|
| 1 | Introduction：用红酒数据说明监督学习、六分类和泛化目标，交代三个模型及主要发现。 |
| 2 | Exploratory Analysis：图 1 展示评分分布及酒精含量重叠，表 1 列出各评分的训练和测试样本数。 |
| 3 | Methods：标准化、神经网络的前向计算、类别加权和 L2 正则化。 |
| 4 | Methods：随机森林的熵和信息增益；RBF-SVM 的非线性核、C、gamma 以及六类之间的 15 个成对分类器。 |
| 5 | Results and Analysis：嵌套交叉验证设计；表 2 列出候选参数及在全部训练集上选定的值。 |
| 6 | Results and Analysis：表 3 比较加权前后的嵌套交叉验证；表 4 汇总加权模型与多数类基线的指标；McNemar 检验（模型之间及与基线）；说明测试集此前已被查看过。 |
| 7 | Results and Analysis：图 2 逐类召回率，图 3 三模型混淆矩阵，解释 4 分酒的召回率与精确率。 |
| 8–9 | 表 5 误差距离；Conclusions：总结三个模型的取舍、极端评分的样本量和成员分工；References（Cortez et al. 2009、McNemar 1947、scikit-learn）。 |

附录给出运行方法、实际终端输出及与提交脚本一致的完整代码。
