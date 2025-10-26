# 快速开始指南

## 1. 环境准备

### 安装Python依赖

#### 使用默认源（国外）
```bash
pip install -r requirements.txt
```

#### 使用国内镜像源（推荐）
```bash
# 清华源（推荐）
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 阿里源
pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple/

# 中科大源
pip install -r requirements.txt -i https://pypi.mirrors.ustc.edu.cn/simple/
```

#### 永久配置镜像源（可选）
Windows PowerShell:
```powershell
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
```

Linux/Mac:
```bash
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
```

### 下载数据集

1. 访问 [Kaggle Retail Rocket数据集](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset)
2. 下载以下文件并放入 `data/raw/` 目录:
   - `events.csv`
   - `item_properties.csv`
   - `category_tree.csv` (可选)

## 2. 数据预处理

```bash
python main.py --mode preprocess
```

这将:
- 加载原始数据
- 创建用户-物品交互矩阵
- 过滤稀疏数据
- 划分训练集和测试集
- 保存处理后的数据到 `data/processed/`

## 3. 数据分析 (可选)

```bash
python main.py --mode analyze
```

生成数据分析报告，包括:
- 用户行为分析
- 商品统计
- 转化漏斗
- 矩阵稀疏性

报告将保存到 `logs/data_analysis_report.txt`

## 4. 训练模型

### 训练所有模型

```bash
python main.py --mode train --algorithm all
```

### 训练特定模型

```bash
# 协同过滤
python main.py --mode train --algorithm cf

# 基于内容
python main.py --mode train --algorithm content

# 流行度
python main.py --mode train --algorithm popularity

# 混合推荐
python main.py --mode train --algorithm hybrid
```

训练好的模型将保存在 `models/` 目录。

## 5. 评估模型

```bash
python main.py --mode evaluate
```

评估指标包括:
- Precision@K
- Recall@K
- F1 Score@K
- NDCG@K
- Hit Rate@K
- MAP (Mean Average Precision)
- MRR (Mean Reciprocal Rank)

结果将保存到 `logs/evaluation_metrics.txt`

## 6. 生成推荐

### 命令行方式

```bash
# 为用户 12345 生成 Top 10 推荐
python main.py --mode recommend --user_id 12345 --top_k 10
```

### API方式

启动API服务:

```bash
python main.py --mode api
```

API将在 `http://localhost:5000` 运行。

## 7. 使用API

### 健康检查

```bash
curl http://localhost:5000/api/health
```

### 获取用户推荐

```bash
# 默认使用混合推荐
curl http://localhost:5000/api/recommend/12345?top_k=10

# 指定算法
curl http://localhost:5000/api/recommend/12345?top_k=10&algorithm=cf
```

支持的算法: `cf`, `content`, `hybrid`, `popularity`

### 获取相似商品

```bash
curl http://localhost:5000/api/similar/56789?top_k=10&algorithm=content
```

### 获取热门商品

```bash
curl http://localhost:5000/api/popular?top_k=20
```

### 批量推荐

```bash
curl -X POST http://localhost:5000/api/batch_recommend \
  -H "Content-Type: application/json" \
  -d '{
    "user_ids": [12345, 67890, 11111],
    "top_k": 10,
    "algorithm": "hybrid"
  }'
```

### 获取系统统计

```bash
curl http://localhost:5000/api/stats
```

## 8. 配置文件

可以修改 `config.yaml` 来调整:
- 数据路径
- 模型参数
- 推荐参数
- API配置
- 日志配置

## 9. 常见问题

### 内存不足

如果遇到内存问题，可以:
1. 增加 `min_interactions` 参数来过滤更多稀疏数据
2. 减少 `n_factors` (SVD的隐因子数量)
3. 限制评估时的测试用户数量

### 模型训练时间过长

1. 减少 `n_epochs` (训练轮数)
2. 使用更简单的算法 (如 KNNBasic 而非 SVD)
3. 使用更少的数据进行训练

### API无法访问

1. 检查端口是否被占用
2. 检查防火墙设置
3. 使用 `--port` 参数指定其他端口

## 10. 项目结构

```
recommend/
├── data/
│   ├── raw/              # 原始数据 (需手动下载)
│   └── processed/        # 处理后的数据
├── src/
│   ├── data_loader.py           # 数据加载
│   ├── data_preprocessor.py     # 数据预处理
│   ├── data_analyzer.py         # 数据分析
│   ├── collaborative_filtering.py  # 协同过滤
│   ├── content_based.py         # 基于内容
│   ├── hybrid_recommender.py    # 混合推荐
│   ├── evaluator.py             # 评估模块
│   └── api.py                   # REST API
├── models/              # 训练好的模型
├── logs/                # 日志和报告
├── main.py              # 主程序
├── config.yaml          # 配置文件
├── requirements.txt     # 依赖包
└── README.md            # 项目说明
```

## 11. 下一步

- 调整 `config.yaml` 中的参数以优化模型性能
- 尝试不同的算法组合
- 添加更多特征工程
- 实现更复杂的混合策略
- 部署到生产环境

## 12. 获取帮助

查看命令行帮助:

```bash
python main.py --help
```
