# 课题3：潜在合规监测点智能挖掘技术研究

> 基于 Transformer + 可解释性机器学习的电力交易合规风险智能分析系统

---

## 一、项目概述

本项目针对电力交易机构合规监管场景，综合运用 **BERT语义编码、聚类分析、跨源盲区挖掘、可解释风险预测、异常检测、TFT时间融合Transformer** 等算法，从两份真实业务数据中自动挖掘潜在合规监测点。

### 核心能力

| 能力 | 算法 | 作用 |
|------|------|------|
| 文本语义理解 | BERT (bert-base-chinese) | 将合规文本编码为768维语义向量 |
| 风险模式发现 | KMeans + DBSCAN | 在语义空间中发现隐藏的合规风险群组 |
| 覆盖盲区挖掘 | TF-IDF + 余弦相似度 | 找出检查标准未覆盖的风险点 |
| 风险等级预测 | GradientBoosting + RandomForest | 预测合规问题的风险等级（低/中/高）|
| 可解释性分析 | SHAP + Attention权重 | 解释模型为什么做出这样的判断 |
| 异常监测点挖掘 | Isolation Forest | 识别偏离常规模式的新型风险 |
| 时序风险预测 | TFT (Temporal Fusion Transformer) | 预测未来合规风险趋势及不确定性区间 |
| 知识库动态更新 | 相似度去重 + 质量校验 | 新发现的监测点自动入库、防重复 |

---

## 二、数据说明

项目使用两份真实业务数据（已包含在项目目录中）：

### 数据源1：电力交易合规问题负面清单

- **文件**：`电力交易合规问题负面清单汇总20260120.xlsx`
- **内容**：129条合规问题记录
- **字段**：

| 列名 | 说明 | 示例 |
|------|------|------|
| 一级分类 | 10个大类 | 市场建设、交易组织、交易结算 等 |
| 二级分类 | 37个细分类 | 规则编制、结算流程、披露内容 等 |
| 具体表现 | 问题的详细描述 | "某省交易中心未按时完成..." |
| 合规风险管控点 | 应如何防范 | "应建立定期审核机制..." |
| 政策文件依据 | 引用的法规 | 《电力市场运行基本规则》等 |
| 相关案例 | 历史发生的真实案例 | "XX省2024年监管中发现..." |
| 案例来源 | 案例的监管年份 | 2023年、2024年电力领域综合监管 |

### 数据源2：电力交易合规检查标准手册

- **文件**：`电力交易合规检查标准手册（2026年版）定稿.docx`
- **内容**：74条检查事项、检查内容、检查标准
- **来源**：北京电力交易中心2026年2月发布

---

## 三、环境配置与运行

### 3.1 环境要求

- Python 3.10+
- macOS / Linux / Windows

### 3.2 安装依赖

```bash
pip install pandas openpyxl python-docx jieba scikit-learn \
            transformers torch shap matplotlib seaborn
```

> 注意：首次运行时 `transformers` 会自动下载 `bert-base-chinese` 模型（约400MB），需要联网。

### 3.3 一键运行

```bash
# 进入项目目录
cd cc_code

# 运行全部分析
python main.py
```

运行完成后，所有结果保存在 `results/` 目录下。

### 3.4 单独运行某个模块

```bash
# 只运行数据预处理
python data_preprocessing.py

# 只运行TFT模型
python tft_model.py
```

---

## 四、项目结构

```
cc_code/
├── main.py                          # 主程序入口（运行这个即可）
├── data_preprocessing.py            # 模块1：数据预处理与特征工程
├── model_analysis.py                # 模块2-7：核心算法模型
├── tft_model.py                     # 模块8：TFT时间融合Transformer
├── 电力交易合规问题负面清单汇总20260120.xlsx    # 数据源1
├── 电力交易合规检查标准手册（2026年版）定稿.docx  # 数据源2
├── 参考论文.pdf                      # 参考论文原文
├── results/                         # 输出目录（运行后自动生成）
│   ├── *.png                        # 16张可视化图表
│   └── *.csv                        # 8个数据文件
└── README.md                        # 本文件
```

---

## 五、分析流程（8个模块）

运行 `main.py` 后，程序按以下顺序依次执行：

```
模块1  数据预处理        → 读取、清洗、分词、TF-IDF、构造风险标签
  ↓
模块2  BERT语义编码      → 将文本编码为768维向量 + Attention关键词提取
  ↓
模块3  聚类分析          → KMeans最优K搜索 + DBSCAN密度聚类
  ↓
模块4  跨源盲区挖掘      → 负面清单 vs 检查标准 语义匹配，找覆盖盲区
  ↓
模块5  风险预测+SHAP     → GradientBoosting/RF/LR 三模型对比 + SHAP解释
  ↓
模块6  异常检测          → Isolation Forest 识别异常合规模式
  ↓
模块7  知识库动态更新    → 模拟新增监测点的入库、去重、质量校验
  ↓
模块8  TFT时序预测       → 策略A(模拟时序) + 策略B(真实数据) 双策略对比
```

---

## 六、输出结果详解

### 6.1 可视化图表（16张）

#### 聚类分析（图1-2）

| 文件名 | 内容 | 解读要点 |
|--------|------|----------|
| `1_clustering_results.png` | KMeans和DBSCAN聚类散点图 | 每个点=一条合规问题，颜色=所属簇，观察问题在语义空间的分布 |
| `2_silhouette_scores.png` | 轮廓系数随K值变化曲线 | K=3时轮廓系数最高，表示分3组最合理 |

#### 跨源盲区挖掘（图3-4）

| 文件名 | 内容 | 解读要点 |
|--------|------|----------|
| `3_cross_source_heatmap.png` | 负面清单×检查标准 语义相似度热力图 | 深色=匹配好，整行浅色=该问题在标准中无对应覆盖（盲区）|
| `4_gap_distribution.png` | 最大匹配度分布直方图 | 红线左侧（约25%）的问题是潜在覆盖盲区 |

#### 风险预测（图5-7）

| 文件名 | 内容 | 解读要点 |
|--------|------|----------|
| `5_shap_importance.png` | SHAP特征重要性Top20 | 哪些关键词对风险预测贡献最大 |
| `6_shap_summary.png` | SHAP Summary Plot | 每个点=一条记录，展示特征值如何影响高风险判定 |
| `7_model_comparison.png` | 三模型准确率对比 | GradientBoosting / RandomForest / 逻辑回归的5折交叉验证结果 |

#### 异常检测（图8）

| 文件名 | 内容 | 解读要点 |
|--------|------|----------|
| `8_anomaly_detection.png` | Isolation Forest异常检测结果 | 红色大点=异常合规问题（潜在新型风险），右图为异常得分分布 |

#### 知识库（图9）

| 文件名 | 内容 | 解读要点 |
|--------|------|----------|
| `9_knowledge_base.png` | 知识库分类分布 + 风险等级饼图 | 左图=各一级分类的问题数量，右图=低/中/高风险占比 |

#### TFT时序预测（图10-16）

| 文件名 | 内容 | 解读要点 |
|--------|------|----------|
| `10_tft_training_loss.png` | 训练/验证损失曲线 | 损失持续下降=模型在正常学习 |
| `11_tft_interval_prediction.png` | 区间预测效果图 | 蓝色带=P10-P90预测区间，红线=P50点预测，黑线=真实值 |
| `12_tft_variable_importance.png` | 策略A变量重要性 | TFT自动发现哪些输入变量对预测最有帮助 |
| `13_tft_attention_heatmap.png` | 可解释多头注意力权重 | 展示模型预测时重点关注了历史的哪些时间点 |
| `14_tft_multistep_mape.png` | 多步预测MAPE变化 | 预测步长越远误差越大（符合预期）|
| `15_tft_real_var_importance.png` | 策略B变量重要性 | 真实数据中"累计问题数"和"平均风险"最重要 |
| `16_tft_strategy_comparison.png` | 双策略指标对比 | 策略A点预测更准，策略B区间覆盖更好 |

### 6.2 数据文件（8个CSV）

#### 清洗后的数据

| 文件名 | 内容 | 用途 |
|--------|------|------|
| `负面清单_cleaned.csv` | 129条清洗后的合规问题（含分类编码、风险等级）| 后续分析的基础数据 |
| `检查标准_cleaned.csv` | 74条结构化的检查事项 | 跨源匹配的标准端数据 |
| `tfidf_features.csv` | 每条记录的50个关键词TF-IDF权重 | 每条问题的"关键词画像" |

#### TFT相关数据

| 文件名 | 内容 | 用途 |
|--------|------|------|
| `tft_策略A_timeseries.csv` | 模拟730天日运行日志数据 | 策略A的输入时序 |
| `tft_策略B_timeseries.csv` | 真实数据构造的季度时序 | 策略B的输入时序 |
| `tft_predictions_A.csv` | 策略A每个时间点的预测结果 | 包含actual、p10、p50、p90四列 |
| `tft_variable_importance.csv` | 各输入变量的重要性权重 | 可解释性分析的量化依据 |
| `tft_strategy_comparison.csv` | 两种策略的PINAW/MAPE/PICP对比 | 策略选择的依据 |

---

## 七、核心算法说明

### 7.1 BERT语义编码

使用 `bert-base-chinese` 预训练模型，将每条合规问题的"具体表现+风险管控点"文本编码为768维语义向量。同时提取最后一层Attention权重，自动识别每条文本中最关键的风险词。

### 7.2 聚类分析

- **KMeans**：通过轮廓系数（Silhouette Score）自动搜索最优聚类数K，将合规问题分成语义相似的群组
- **DBSCAN**：基于密度的聚类，不需要预设K值，能自动发现噪声点（可能是新型风险模式）

### 7.3 跨源盲区挖掘

将负面清单的每条问题与检查标准的每条事项计算TF-IDF余弦相似度，生成相似度矩阵。最大匹配度低于25%分位数的问题被标记为"覆盖盲区"——即现有检查标准可能未充分覆盖的风险点。

### 7.4 风险预测 + SHAP可解释性

- **特征**：TF-IDF文本特征(500维) + 分类编码(2维)
- **模型**：GradientBoosting、RandomForest、逻辑回归三模型对比
- **评估**：5折分层交叉验证
- **SHAP**：基于Shapley值的特征贡献度分析，解释每个特征对预测结果的推动方向和力度

### 7.5 Isolation Forest异常检测

在BERT编码的768维语义空间中，通过随机分割树检测"孤立"的样本。异常得分越低的样本越偏离主流模式，这些就是**潜在的新型合规监测点**。

### 7.6 TFT时间融合Transformer

复刻参考论文《基于多场景聚类和可解释时间融合Transformer网络的乡村地区净负荷区间预测》的TFT网络架构，适配到合规风险预测场景。

**网络结构**：

```
输入层
  ├── 历史观测变量 ──→ 变量筛选网络 ──→ LSTM编码器 ─┐
  ├── 未来已知变量 ──→ 变量筛选网络 ──→ LSTM解码器 ─┤
  └── 静态协变量   ──→ 静态编码器 ──────────────────┘
                                                     ↓
                                        可解释多头注意力层
                                                     ↓
                                          门控残差网络(GRN)
                                                     ↓
                                        分位数输出层 (P10/P50/P90)
```

**双策略对比**：

| 项目 | 策略A：模拟时序 | 策略B：真实数据时序 |
|------|---------------|-------------------|
| 数据来源 | 基于真实分类权重模拟730天日志 | 从129条记录按年份×季度构造 |
| 时间步长 | 30天历史 → 预测7天 | 8季度历史 → 预测4季度 |
| 序列数量 | 694个滑窗样本 | 1480个样本（Bootstrap增广）|
| 模型规模 | hidden=32, heads=4 | hidden=16, heads=2 |
| 评价指标 | PINAW / MAPE / PICP | PINAW / MAPE / PICP |

**评价指标含义**：
- **PINAW**（区间宽度）：预测区间越窄越好，表示预测越精确
- **MAPE**（点预测误差）：P50点预测与真实值的平均误差百分比，越小越好
- **PICP**（区间覆盖率）：真实值落在P10-P90区间内的比例，越高越好（目标>80%）

---

## 八、常见问题

### Q1：运行报错 `No module named 'xxx'`
安装缺失的依赖：
```bash
pip install pandas openpyxl python-docx jieba scikit-learn transformers torch shap matplotlib seaborn
```

### Q2：BERT模型下载慢或失败
可以手动下载 `bert-base-chinese` 到本地，然后修改 `model_analysis.py` 中的模型路径：
```python
# 将 'bert-base-chinese' 替换为本地路径
tokenizer = BertTokenizer.from_pretrained('/path/to/bert-base-chinese')
model = BertModel.from_pretrained('/path/to/bert-base-chinese')
```

### Q3：运行时间大约多长？
- 数据预处理：约5秒
- BERT编码：首次约2-3分钟（含模型下载），之后约30秒
- 聚类+风险预测+异常检测：约20秒
- TFT策略A训练：约1-2分钟
- TFT策略B训练：约1-2分钟
- **总计：约5-8分钟**

### Q4：XGBoost/LightGBM 报错 libomp
macOS上XGBoost和LightGBM需要OpenMP支持。项目已改用sklearn自带的GradientBoosting，无需额外安装。如确实需要XGBoost，运行：
```bash
brew install libomp
pip install xgboost
```

### Q5：如何只运行部分模块？
每个 `.py` 文件都可以独立运行：
```bash
python data_preprocessing.py   # 只做数据预处理
python tft_model.py            # 只跑TFT模型
```

---

## 九、参考文献

- 梁睿, 金沫含, 朱慧君, 等. 基于多场景聚类和可解释时间融合Transformer网络的乡村地区净负荷区间预测[J]. 电网技术, 2025, 49(12): 5019-5027.
- Lim B, Arik S O, Loeff N, et al. Temporal fusion transformers for interpretable multi-horizon time series forecasting[J]. International Journal of Forecasting, 2021, 37(4): 1748-1764.
- Lundberg S M, Lee S I. A unified approach to interpreting model predictions[C]. NeurIPS, 2017.
- Devlin J, Chang M W, Lee K, et al. BERT: Pre-training of deep bidirectional transformers for language understanding[C]. NAACL, 2019.
