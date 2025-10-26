# 个性化推荐系统 - Retail Rocket电商数据集

## 项目简介

基于Retail Rocket电商数据集的个性化推荐系统，通过分析用户的购买历史和浏览行为，使用多种数据挖掘技术提供个性化的商品推荐。

## 数据集

数据集来源：[Retail Rocket E-commerce Dataset](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset)

数据集包含：
- **events.csv**: 用户行为事件数据（浏览、加购、购买）
- **item_properties.csv**: 商品属性数据
- **category_tree.csv**: 商品类别树结构

## 项目结构

```
recommend/
├── data/
│   ├── raw/              # 原始数据集（从Kaggle下载）
│   └── processed/        # 处理后的数据
├── src/
│   ├── __init__.py
│   ├── data_loader.py           # 数据加载模块
│   ├── data_preprocessor.py     # 数据预处理模块
│   ├── data_analyzer.py         # 数据分析模块
│   ├── collaborative_filtering.py  # 协同过滤算法
│   ├── content_based.py         # 基于内容的推荐
│   ├── hybrid_recommender.py    # 混合推荐系统
│   ├── evaluator.py             # 评估模块
│   └── api.py                   # REST API接口
├── models/              # 保存训练好的模型
├── logs/                # 日志文件
├── main.py              # 主程序入口
├── requirements.txt     # 依赖包
├── config.yaml          # 配置文件
└── README.md            # 项目说明文档
```

## 功能特性

### 推荐算法
1. **协同过滤（Collaborative Filtering）**
   - 基于用户的协同过滤（User-based CF）
   - 基于物品的协同过滤（Item-based CF）
   - 矩阵分解（Matrix Factorization - SVD/ALS）

2. **基于内容的推荐（Content-based）**
   - 商品属性相似度
   - 用户行为序列分析

3. **混合推荐（Hybrid）**
   - 结合协同过滤和基于内容的推荐
   - 加权融合策略

### 评估指标
- Precision@K
- Recall@K
- NDCG（Normalized Discounted Cumulative Gain）
- MAP（Mean Average Precision）
- Coverage（覆盖率）

## 安装和使用

### 1. 安装依赖

#### 使用默认源
```bash
pip install -r requirements.txt
```

#### 使用国内镜像源（推荐，速度更快）
```bash
# 清华源
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 阿里源
pip install -r requirements.txt -i https://mirrors.aliyun.com/pypi/simple/

# 中科大源
pip install -r requirements.txt -i https://pypi.mirrors.ustc.edu.cn/simple/

# 豆瓣源
pip install -r requirements.txt -i https://pypi.douban.com/simple/
```

### 2. 下载数据集

从 [Kaggle](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset) 下载数据集，并将以下文件放入 `data/raw/` 目录：
- events.csv
- item_properties.csv
- category_tree.csv

### 3. 数据预处理

```bash
python main.py --mode preprocess
```

### 4. 训练模型

```bash
python main.py --mode train --algorithm all
```

可选算法：`collaborative`, `content_based`, `hybrid`, `all`

### 5. 生成推荐

```bash
python main.py --mode recommend --user_id <user_id> --top_k 10
```

### 6. 评估模型

```bash
python main.py --mode evaluate
```

### 7. 启动API服务

```bash
python main.py --mode api --port 5000
```

## API接口

启动API服务后，可以通过以下接口获取推荐：

### 获取用户推荐
```
GET /api/recommend/<user_id>?top_k=10
```

### 获取相似商品
```
GET /api/similar/<item_id>?top_k=10
```

### 获取热门商品
```
GET /api/popular?top_k=20
```

## 技术栈

- **Python 3.8+**
- **数据处理**: pandas, numpy
- **机器学习**: scikit-learn, surprise
- **深度学习**: TensorFlow/PyTorch (可选)
- **API框架**: Flask
- **数据可视化**: matplotlib, seaborn
- **日志**: logging

## 性能优化

- 使用稀疏矩阵优化内存使用
- 预计算用户-物品交互矩阵
- 模型结果缓存
- 批量推荐处理

## 许可证

MIT License

## 作者

Ginso02

## 更新日志

- 2025-10-25: 项目初始化
