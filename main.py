"""
个性化推荐系统 - 主程序
提供命令行接口用于数据处理、模型训练、评估和API服务
"""

import argparse
import os
import sys
import yaml
from loguru import logger

# 导入所有模块
from src.data_loader import DataLoader, get_data_info
from src.data_preprocessor import DataPreprocessor, preprocess_pipeline
from src.data_analyzer import DataAnalyzer
from src.collaborative_filtering import CollaborativeFiltering, PopularityRecommender
from src.content_based import ContentBasedRecommender
from src.hybrid_recommender import HybridRecommender
from src.evaluator import RecommenderEvaluator
from src.api import initialize_models, run_api


def load_config(config_path: str = "config.yaml") -> dict:
    """加载配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config


def setup_logging(config: dict):
    """设置日志"""
    log_config = config.get('logging', {})
    logger.add(
        log_config.get('file', 'logs/recommender.log'),
        rotation="100 MB",
        level=log_config.get('level', 'INFO')
    )


def preprocess_data(config: dict):
    """数据预处理流程"""
    logger.info("=" * 80)
    logger.info("开始数据预处理")
    logger.info("=" * 80)
    
    # 加载原始数据
    data_config = config.get('data', {})
    loader = DataLoader(data_config.get('raw_dir', 'data/raw'))
    
    try:
        events, item_properties, category_tree = loader.load_all()
        
        # 显示数据信息
        info = get_data_info(events, item_properties)
        logger.info(f"总用户数: {info['total_users']:,}")
        logger.info(f"总商品数: {info['total_items']:,}")
        logger.info(f"总事件数: {info['total_events']:,}")
        
        # 预处理
        rec_config = config.get('recommendation', {})
        processed_data = preprocess_pipeline(
            events, 
            item_properties,
            min_user_interactions=rec_config.get('min_interactions', 3),
            min_item_interactions=rec_config.get('min_interactions', 3),
            test_size=rec_config.get('test_size', 0.2),
            random_state=rec_config.get('random_state', 42)
        )
        
        # 保存处理后的数据
        preprocessor = DataPreprocessor()
        preprocessor.save_processed_data(
            processed_data, 
            data_config.get('processed_dir', 'data/processed')
        )
        
        logger.info("数据预处理完成!")
        
    except FileNotFoundError as e:
        logger.error(f"数据文件未找到: {e}")
        logger.error("请先从 Kaggle 下载数据集到 data/raw/ 目录")
        sys.exit(1)


def analyze_data(config: dict):
    """数据分析流程"""
    logger.info("=" * 80)
    logger.info("开始数据分析")
    logger.info("=" * 80)
    
    # 加载数据
    loader = DataLoader()
    events, item_props, _ = loader.load_all()
    
    # 加载预处理数据
    preprocessor = DataPreprocessor()
    processed_data = preprocessor.load_processed_data()
    
    # 分析
    analyzer = DataAnalyzer()
    report = analyzer.generate_report(
        events, 
        processed_data.get('interactions'), 
        item_props
    )
    
    print("\n" + report)
    logger.info("数据分析完成!")


def train_models(config: dict, algorithm: str = 'all'):
    """训练模型"""
    logger.info("=" * 80)
    logger.info(f"开始训练模型: {algorithm}")
    logger.info("=" * 80)
    
    # 加载预处理数据
    preprocessor = DataPreprocessor()
    data = preprocessor.load_processed_data()
    
    if not data:
        logger.error("未找到预处理数据，请先运行预处理")
        sys.exit(1)
    
    train_data = data['train_data']
    test_data = data['test_data']
    
    # 训练协同过滤模型
    if algorithm in ['cf', 'collaborative', 'all']:
        logger.info("训练协同过滤模型...")
        cf_config = config.get('collaborative_filtering', {})
        
        cf_model = CollaborativeFiltering(
            algorithm=cf_config.get('algorithm', 'SVD'),
            n_factors=cf_config.get('n_factors', 100),
            n_epochs=cf_config.get('n_epochs', 20),
            lr_all=cf_config.get('lr_all', 0.005),
            reg_all=cf_config.get('reg_all', 0.02)
        )
        
        cf_model.train(train_data)
        
        # 评估
        metrics = cf_model.evaluate(test_data)
        logger.info(f"协同过滤模型评估: RMSE={metrics['RMSE']:.4f}, MAE={metrics['MAE']:.4f}")
        
        # 保存
        cf_model.save()
        logger.info("协同过滤模型已保存")
    
    # 训练内容推荐模型
    if algorithm in ['content', 'content_based', 'all']:
        logger.info("训练基于内容的推荐模型...")
        
        # 加载商品属性
        loader = DataLoader()
        _, item_props, _ = loader.load_all()
        
        content_config = config.get('content_based', {})
        content_model = ContentBasedRecommender(
            similarity_metric=content_config.get('similarity_metric', 'cosine')
        )
        
        content_model.train(item_props, train_data)
        content_model.save()
        logger.info("内容推荐模型已保存")
    
    # 训练流行度模型
    if algorithm in ['popularity', 'all']:
        logger.info("训练流行度模型...")
        
        pop_model = PopularityRecommender()
        pop_model.train(train_data)
        pop_model.save()
        logger.info("流行度模型已保存")
    
    # 创建混合推荐器
    if algorithm in ['hybrid', 'all']:
        logger.info("创建混合推荐器...")
        
        # 加载模型
        cf_model = CollaborativeFiltering.load()
        content_model = ContentBasedRecommender.load()
        
        hybrid_config = config.get('hybrid', {})
        hybrid = HybridRecommender(
            cf_model, 
            content_model,
            cf_weight=hybrid_config.get('cf_weight', 0.6),
            content_weight=hybrid_config.get('content_weight', 0.4),
            strategy=hybrid_config.get('strategy', 'weighted')
        )
        
        hybrid.save()
        logger.info("混合推荐器已保存")
    
    logger.info("模型训练完成!")


def evaluate_models(config: dict):
    """评估模型"""
    logger.info("=" * 80)
    logger.info("开始评估模型")
    logger.info("=" * 80)
    
    # 加载数据
    preprocessor = DataPreprocessor()
    data = preprocessor.load_processed_data()
    
    test_data = data['test_data']
    all_items = list(data['item_to_idx'].keys())
    
    # 准备测试集（ground truth）
    ground_truth = {}
    for user_id in test_data['user_id'].unique():
        user_test = test_data[test_data['user_id'] == user_id]
        ground_truth[user_id] = user_test['item_id'].tolist()
    
    # 加载模型
    logger.info("加载混合推荐模型...")
    cf_model = CollaborativeFiltering.load()
    content_model = ContentBasedRecommender.load()
    hybrid = HybridRecommender.load_with_models(cf_model, content_model)
    
    # 生成推荐
    logger.info("生成推荐...")
    test_users = list(ground_truth.keys())[:1000]  # 限制测试用户数
    recommendations = {}
    
    for user_id in test_users:
        recs = hybrid.recommend_for_user(user_id, all_items, top_k=20)
        recommendations[user_id] = [item_id for item_id, _ in recs]
    
    # 评估
    evaluator = RecommenderEvaluator()
    eval_config = config.get('evaluation', {})
    
    metrics = evaluator.evaluate_model(
        recommendations,
        {uid: ground_truth[uid] for uid in test_users},
        k_values=eval_config.get('k_values', [5, 10, 20])
    )
    
    # 保存指标
    evaluator.save_metrics(metrics)
    
    logger.info("模型评估完成!")


def generate_recommendations(config: dict, user_id: int, top_k: int = 10):
    """为指定用户生成推荐"""
    logger.info(f"为用户 {user_id} 生成推荐 (Top {top_k})")
    
    # 加载数据和模型
    preprocessor = DataPreprocessor()
    data = preprocessor.load_processed_data()
    
    cf_model = CollaborativeFiltering.load()
    content_model = ContentBasedRecommender.load()
    hybrid = HybridRecommender.load_with_models(cf_model, content_model)
    
    all_items = list(data['item_to_idx'].keys())
    
    # 生成推荐
    recommendations = hybrid.recommend_for_user(user_id, all_items, top_k=top_k)
    
    print(f"\n为用户 {user_id} 的推荐 (Top {top_k}):")
    print("-" * 60)
    for rank, (item_id, score) in enumerate(recommendations, 1):
        print(f"{rank}. 商品ID: {item_id}, 得分: {score:.4f}")


def start_api(config: dict, port: int = None):
    """启动API服务"""
    logger.info("=" * 80)
    logger.info("启动API服务")
    logger.info("=" * 80)
    
    # 初始化模型
    initialize_models()
    
    # 启动服务
    api_config = config.get('api', {})
    run_api(
        host=api_config.get('host', '0.0.0.0'),
        port=port or api_config.get('port', 5000),
        debug=api_config.get('debug', False)
    )


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='个性化推荐系统')
    
    parser.add_argument(
        '--mode',
        type=str,
        required=True,
        choices=['preprocess', 'analyze', 'train', 'evaluate', 'recommend', 'api'],
        help='运行模式'
    )
    
    parser.add_argument(
        '--algorithm',
        type=str,
        default='all',
        choices=['als', 'svd', 'item_knn', 'user_knn', 'cf', 'collaborative', 'content', 'content_based', 'hybrid', 'popularity', 'all'],
        help='训练的算法类型 (仅用于 train 模式): als=ALS矩阵分解, svd=奇异值分解, item_knn=物品协同过滤, user_knn=用户协同过滤'
    )
    
    parser.add_argument(
        '--user_id',
        type=int,
        help='用户ID (仅用于 recommend 模式)'
    )
    
    parser.add_argument(
        '--top_k',
        type=int,
        default=10,
        help='推荐数量 (仅用于 recommend 模式)'
    )
    
    parser.add_argument(
        '--port',
        type=int,
        help='API服务端口 (仅用于 api 模式)'
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default='config.yaml',
        help='配置文件路径'
    )
    
    args = parser.parse_args()
    
    # 加载配置
    config = load_config(args.config)
    
    # 设置日志
    setup_logging(config)
    
    # 根据模式执行相应操作
    if args.mode == 'preprocess':
        preprocess_data(config)
    
    elif args.mode == 'analyze':
        analyze_data(config)
    
    elif args.mode == 'train':
        train_models(config, args.algorithm)
    
    elif args.mode == 'evaluate':
        evaluate_models(config)
    
    elif args.mode == 'recommend':
        if not args.user_id:
            logger.error("请指定 --user_id 参数")
            sys.exit(1)
        generate_recommendations(config, args.user_id, args.top_k)
    
    elif args.mode == 'api':
        start_api(config, args.port)


if __name__ == "__main__":
    main()
