# ReAM：面向不完整与冲突地理证据的可靠性感知地理实体匹配

本仓库提供 ReAM（Reliability-Aware Geospatial Entity Matching）的实现。模型显式区分证据“是否可用”与“当前候选对上是否可靠”，分别编码文本、空间和邻域证据，并使用候选对级的分支正确性概率作为融合权重依据。

## 参考实验环境

| 项目 | 配置 |
|---|---|
| 操作系统 | Ubuntu 22.04 LTS 64-bit |
| Python | 3.10.14 |
| PyTorch | 2.3.1 |
| CUDA | 12.1 |
| Transformers | 4.41.2 |
| NumPy | 1.26.4 |
| scikit-learn | 1.5.0 |
| PyYAML | 6.0.1 |
| tqdm | 4.66.4 |
| GPU | 1 × NVIDIA RTX A6000 48 GB |
| 混合精度 | BF16 |

使用 Conda：

```bash
conda env create -f environment.yml
conda activate ream
```

或使用固定依赖文件：

```bash
python3.10 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements-lock.txt
pip install -e . --no-deps
```

数据预处理可在 CPU 上运行，模型训练需要 CUDA。

## 方法实现

- 文本、空间、邻域三个证据分支；
- `bert-base-uncased`，最大长度 128，三个分支表示维度均为 128；
- 空间特征：大圆距离、源内局部密度、最近替代候选间隔、类别典型空间尺度；
- 邻域半径 500 m，每侧最多保留 15 个邻居；
- 邻居名称字符 CNN：卷积核 2/3/4/5，每种 32 通道，字符嵌入 32 维；类别使用 32 维嵌入；
- 相对距离使用 16 个 RBF；
- 双向软邻域对应，默认 `beta=0.2`、`T=1.0`；
- 两层可靠性头，隐藏维度 64，GELU，dropout 0.1；
- 仅在可用分支之间归一化融合权重；
- 前 5 个 epoch 只训练三个分支，之后进入联合训练；
- 每轮联合训练后刷新分支正确性标记；
- 总损失 `L_match + 0.3 L_branch + 0.2 L_rel`；
- AdamW，文本编码器学习率 `2e-5`，其他模块 `1e-4`，weight decay 0.01；
- batch size 64，最多 25 epoch，patience 5；
- F1、ECE、Brier、风险-覆盖率曲线、AURC 与分支可靠性校准；
- 变体：static average、Attention+CD、Confidence+CD、移除可靠性监督、移除质量特征、移除受控退化训练。

## Geo-ER 数据

实验使用公开 Geo-ER benchmark，不在本仓库重复分发原始数据。使用官方固定的 train/validation/test 划分，候选对不做重新划分。

八个任务为：

- Singapore：OSM-Foursquare、OSM-Yelp；
- Edinburgh：OSM-Foursquare、OSM-Yelp；
- Toronto：OSM-Foursquare、OSM-Yelp；
- Pittsburgh：OSM-Foursquare、OSM-Yelp。

数据目录：

```text
data/prepared/
  osm_fsq/{singapore,edinburgh,toronto,pittsburgh}/{train,valid,test}.jsonl
  osm_yelp/{singapore,edinburgh,toronto,pittsburgh}/{train,valid,test}.jsonl
```

### 数据准备

Geo-ER 把一对候选记录序列化为 `<entity1>\t<entity2>\t<label>`。源内密度、邻居列表与邻居类别需要各数据源的完整实体清单，每个官方划分单独转换：

```bash
python scripts/prepare_geoer.py pairs \
  --input data/raw/train.txt \
  --output data/prepared/osm_fsq/singapore/train.jsonl \
  --city singapore \
  --source-pair osm_fsq \
  --left-inventory data/inventory/singapore_osm.jsonl \
  --right-inventory data/inventory/singapore_foursquare.jsonl
```

实体清单为 JSONL，每行包含 `entity_id`、`name`、`lat`、`lon` 和可选的 `category`。候选记录按 `entity_id` 关联到清单；官方文件没有标识符时，按唯一的“名称 + 坐标”匹配。

没有实体清单时，省略两个 `--*-inventory` 参数，再挂接 Geo-ER 的邻居 JSON：

```bash
python scripts/prepare_geoer.py neighbors \
  --pairs data/prepared/train.jsonl \
  --neighbors data/raw/train_neighbors.json \
  --output data/prepared/train_with_neighbors.jsonl
```

邻居列表会过滤到 500 m 并按距离排序。此时源内密度取 0、邻居类别留空，除非邻居 JSON 提供 `category1` 和 `category2` 数组。

### 候选对记录格式

每条候选对记录包含以下由转换脚本生成的字段：

- `neighbors`：同数据源中 500 m 内、排除自身、按距离排序的邻居，最多 15 个，是邻域分支的输入；
- `spatial_neighbor_count`：同数据源 500 m 内的实体数量，除以 500 m 圆盘面积得到源内密度。它与 `neighbors` 分开保存，所以邻域删除只影响邻域分支；
- `spatial_category` 与 `category_key`：选择类别典型空间尺度所用的类别，在文本遮蔽之前固定，遮蔽 `category` 字段不改变空间分支；
- `nearest_candidate_margin_m`：两侧“最近替代候选距离减当前候选距离”中的较小值，只在当前官方划分内计算；坐标缺失或没有替代候选时为 `null`，坐标偏移后重新计算；

典型空间尺度与归一化统计量只由训练行估计，验证集和测试集不参与。留一城市实验中由三个训练城市估计。

## 训练

每个主任务执行 5 次独立训练。固定数据划分不变，仅改变模型初始化、mini-batch 顺序与退化随机状态。种子：`13, 29, 47, 71, 101`。

```bash
python scripts/train.py \
  --train data/prepared/osm_fsq/singapore/train.jsonl \
  --valid data/prepared/osm_fsq/singapore/valid.jsonl \
  --output outputs/sin_osm_fsq/seed_13 \
  --seed 13
```

常规 8 项任务使用预设的 `beta=0.2`、`T=1.0`；留一城市实验的网格搜索通过 `--beta` 和 `--temperature` 覆盖。

训练设置：

- 最大 25 epoch；
- 前 5 epoch 为 branch-only warm-up；
- 最佳模型与早停只从联合训练轮次中选择；
- validation F1 早停，patience=5；
- batch size=64；
- BERT 学习率 `2e-5`；
- 其他模块学习率 `1e-4`；
- AdamW weight decay=0.01；
- dropout=0.1；
- branch correctness threshold=0.5；
- 最终 matching threshold 只在 validation set 上选择。

最佳模型保存为 `best.pt`，同目录下的 `checkpoint.json` 保存配置、融合变体、训练统计量、判定阈值、所选轮次与验证 F1。

## 评估

```bash
python scripts/evaluate.py \
  --data data/prepared/osm_fsq/singapore/test.jsonl \
  --checkpoint outputs/sin_osm_fsq/seed_13/best.pt \
  --output outputs/sin_osm_fsq/seed_13/test_metrics.json
```

评估脚本从 `checkpoint.json` 恢复模型配置、融合变体与训练统计量，消融模型按其训练时的形态评估。输出包括 F1、15-bin ECE、Brier、AURC、branch probability 与 normalized fusion weight；可靠性融合另外输出 predicted reliability 与 branch calibration bins。

## 受控证据退化

每个 batch 内的比例为：50% 原始证据、35% 单证据退化、15% 双证据复合退化。

单证据退化范围：

- 文本字段遮蔽：0.10–0.40；
- 坐标偏移：20–200 m；
- 邻域删除：0.20–0.60；
- 属性冲突：从同一 city、source pair、split 的非匹配 donor 中替换，排除真实匹配实体。

复合条件为：30% 文本遮蔽 + 100 m 坐标偏移。

生成单证据退化条件下的测试集：

```bash
python scripts/degradation_eval.py --data data/prepared/test.jsonl --kind text_mask --output-dir data/degraded/text
python scripts/degradation_eval.py --data data/prepared/test.jsonl --kind coordinate_shift --output-dir data/degraded/spatial
python scripts/degradation_eval.py --data data/prepared/test.jsonl --kind neighborhood_delete --output-dir data/degraded/neighborhood
python scripts/degradation_eval.py --data data/prepared/test.jsonl --kind attribute_conflict --output-dir data/degraded/conflict
```

生成复合退化条件下的测试集：

```bash
python scripts/compound_eval.py \
  --data data/prepared/test.jsonl \
  --text-mask 0.30 \
  --coordinate-shift-m 100 \
  --output data/degraded/compound.jsonl
```

退化只改变目标证据的状态，candidate set 与 ground-truth label 保持不变。对退化后的数据运行 `scripts/evaluate.py` 即可得到对应的指标。

## 消融

```bash
bash scripts/run_ablation.sh data/prepared/train.jsonl data/prepared/valid.jsonl outputs/ablation
```

依次训练：完整 ReAM、static average、Attention+CD、Confidence+CD、移除可靠性监督、移除质量特征、移除受控退化训练。

## 留一城市实验

```bash
bash scripts/run_cross_city.sh data/prepared outputs/cross_city
bash scripts/run_cross_city.sh data/prepared outputs/cross_city_attention --fusion attention
```

共 8 折，每个“数据源组合 × 被留出城市”一折。每折合并同一数据源组合下其余三座城市的训练分区与验证分区，在合并验证集上对 `beta`∈{0.1, 0.2, 0.5, 1.0} 与 `T`∈{0.5, 1.0, 2.0} 做网格搜索，再用选定的设置对被留出城市的测试分区评估一次。被留出的城市不参与超参数选择、归一化统计量与典型空间尺度的估计。

`summary.json` 报告各任务 F1、每座城市两个任务的等权平均，以及四座城市的均值和跨种子样本标准差。

## 评价约束

- Geo-ER 官方候选集及固定 split 保持不变；
- 不做正负样本重采样，也不使用 class weighting；
- spatial scale 与标准化统计量只由训练分区估计；
- neighborhood deletion 只改变邻域分支的当前邻居集合；空间分支的 density 取自 `spatial_neighbor_count`；
- 文本遮蔽、坐标偏移、邻域删除和属性冲突只作用于目标分支；
- 训练视图由种子、轮次和样本序号确定，正确性标记刷新使用该样本下一轮训练的同一退化视图；
- 正常 inference 不注入 degradation；
- attribute-conflict donor 限制在当前数据分区内，并排除真实匹配实体。

## 目录结构

```text
configs/                 模型与训练配置
scripts/                 数据准备、训练、评估、退化、消融、跨城市入口
src/ream/                ReAM 核心实现
requirements.txt         最低依赖范围
requirements-lock.txt    固定依赖
environment.yml          Conda 环境
README.md                英文说明
README_CN.md             中文说明
```

## 引用

如使用 Geo-ER benchmark，请引用 Geo-ER 原始论文及其公开仓库。
