# ESE 4170 红酒质量分类报告写作提纲

正文按 6.5 页规划，余下半页用于参考文献和排版。图题、表题及表格采用英文，便于直接放入报告。

## 1. Introduction（约半页）

第一段用这个项目说明监督学习：理化测量是输入，专家给出的质量等级是训练标签。介绍葡萄牙 Vinho Verde 红酒数据和 11 项输入，引用 Cortez et al. (2009)。第二段给出六分类问题、三种模型和一句主要发现。可用以下句子收尾：

The weighted neural network achieved the highest mean cross-validation macro-F1 (0.367). On the held-out test set, the weighted random forest achieved the highest macro-F1 (0.326) and accuracy (58.8%) among the three models.

## 2. Exploratory Analysis of the Data Set（约 1.25 页）

先交代分析对象。原始数据有 1,599 行，去掉 240 条完全重复记录后有 1,359 行。说明去重可避免完全相同的记录跨训练集与测试集。然后围绕图 1 写两段：5、6 分占 1,112/1,359（81.8%），解释为什么评估要考虑少数类。5、6、7 分酒的酒精含量中位数分别为 9.6%、10.5%、11.6%；分布仍然重叠，单一指标难以划清等级。对 3 分和 8 分的箱线图需结合样本数解读。

![Quality distribution and alcohol by score](figure_1_wine_profiles.png)

**Figure 1.** Expert quality scores and alcohol content in 1,359 red wines after duplicate removal. Panel A gives the number of wines per score. In panel B, the line inside each box marks the median and the box spans the middle 50% of observations.

## 3. Methods（约 1.5 页）

先交代三个模型使用相同的 11 项特征和六个标签，再按表 1 各写一小段。解释 ANN 用反向传播学习非线性关系，类别加权提高低频等级在损失中的权重；随机森林综合多棵树的预测，限深和叶节点最小样本数控制复杂度；Gaussian NB 按类别估计各特征的高斯分布，在条件独立假设下合并证据。说明 ANN 和 NB 的标准化在每个训练折内拟合，ANN 的样本权重也在每次拟合时重新计算。当前提交复现已选定的配置。若描述早期调参过程，可引用当时的训练集搜索记录。

**Table 1. Model configurations used in the final experiment.**

| Model | Preprocessing and weighting | Configuration |
|---|---|---|
| Neural network | Standardized features; inverse-frequency sample weights | One hidden layer of 32 units; L2 penalty 0.1; initial learning rate 0.001; maximum 2,000 iterations |
| Random forest | Unscaled features; inverse-frequency class weights | 500 trees; maximum depth 10; minimum 4 samples per leaf; square-root feature sampling |
| Gaussian naive Bayes | Standardized features; empirical class priors | Class-conditional Gaussian features; variance smoothing 1e−11 |

## 4. Results and Analysis（约 2.75 页）

第一段写评估设计。去重后分层划分 1,087 条训练记录和 272 条测试记录（随机种子 42）。训练集内做分层五折交叉验证，按平均 macro-F1 比较模型。表中的 ± 表示五折得分的标准差。说明 accuracy 按样本计，balanced accuracy 是六类召回率的平均，macro-F1 是六类 F1 的平均。

**Table 2. Cross-validation and held-out test performance on the six-class task.**

| Model | CV macro-F1 (mean ± SD) | Test accuracy | Test balanced accuracy | Test macro-F1 |
|---|---:|---:|---:|---:|
| Weighted ANN | **0.367 ± 0.064** | 50.4% | **35.3%** | 0.304 |
| Weighted random forest | 0.342 ± 0.068 | **58.8%** | 33.3% | **0.326** |
| Gaussian NB | 0.347 ± 0.064 | 54.4% | 30.1% | 0.295 |

第二段比较表 2。ANN 在训练集交叉验证中领先，随机森林在此次测试集的 accuracy 和 macro-F1 上领先。比较模型时交代所用指标、数据划分和折间波动。

![Test recall by true quality](figure_2_class_recall.png)

**Figure 2.** Recall by expert quality score on the held-out test set. The count under each score gives the denominator for recall. All three models missed both score-3 wines and all three score-8 wines.

第三段用图 2 解释指标差异。ANN 对 4 分酒识别出 6/11，随机森林识别出 2/11；对 5 分酒，随机森林识别出 82/116，ANN 识别出 66/116。ANN 对部分少数类的较高召回率有助于解释它为何获得最高的 balanced accuracy。

![Test confusion matrices](../figures/confusion_matrices.png)

**Figure 3.** Confusion matrices for the three classifiers on the same 272 test wines. Rows show expert scores, columns show predicted scores, and cell values are counts.

最后用图 3 回答“错在哪里”。随机森林的 112 个错误里有 100 个只差一分。可以把这个数字作为等级有序性的补充解释，同时保留表 2 中严格的六分类指标。版面紧张时，正文保留这个例子，把完整图 3 移入附录。

## 5. Conclusions（约半页）

用一段回答研究问题：模型能区分部分质量差异，精确预测相邻等级仍有困难。指出极端等级在测试集中只有 2 和 3 条，一次划分无法稳定评价这两类的表现。若写未来工作，可以提出收集更多极端评分样本或用重复分层划分评估稳定性。最后按实际工作填写三位成员的姓名和贡献。

## 6. Appendix（不计入七页）

放完整 wine_project.py、运行命令 python wine_project.py 和实际终端输出。可附每类 precision、recall、F1、support（results/per_class_metrics.csv）和正文未放的混淆矩阵。提交 PDF 时另附可运行 Python 代码，保留其所需 CSV 和依赖说明。

**Dataset reference.** Cortez, P., Cerdeira, A., Almeida, F., Matos, T., & Reis, J. (2009). Modeling wine preferences by data mining from physicochemical properties. Decision Support Systems, 47(4), 547–553.
