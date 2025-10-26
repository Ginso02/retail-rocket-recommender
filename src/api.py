"""
REST API接口
提供推荐系统的HTTP API服务
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
from typing import Dict, List
import os
import yaml
from loguru import logger

# 导入推荐模块
from src.collaborative_filtering import CollaborativeFiltering, PopularityRecommender
from src.content_based import ContentBasedRecommender
from src.hybrid_recommender import HybridRecommender
from src.data_preprocessor import DataPreprocessor


app = Flask(__name__)
CORS(app)

# 全局变量存储模型
models = {
    'cf': None,
    'content': None,
    'hybrid': None,
    'popularity': None
}

# 数据
data_cache = {
    'train_data': None,
    'all_items': [],
    'user_items': {}  # 缓存每个用户已交互的商品
}


def load_config(config_path: str = "config.yaml") -> dict:
    """加载配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config


def initialize_models():
    """初始化所有模型"""
    logger.info("初始化推荐模型...")
    
    try:
        # 加载预处理数据
        preprocessor = DataPreprocessor()
        processed_data = preprocessor.load_processed_data()
        data_cache['train_data'] = processed_data.get('train_data')
        data_cache['all_items'] = list(processed_data.get('item_to_idx', {}).keys())
        
        # 缓存用户已交互商品
        if data_cache['train_data'] is not None:
            for user_id in data_cache['train_data']['user_id'].unique():
                user_data = data_cache['train_data'][
                    data_cache['train_data']['user_id'] == user_id
                ]
                data_cache['user_items'][user_id] = user_data['item_id'].tolist()
        
        logger.info(f"加载了 {len(data_cache['all_items'])} 个商品")
        
        # 加载模型 - 支持多种文件名
        cf_model_paths = [
            "models/collaborative_filtering.pkl",
            "models/cf_als_model.pkl",
            "models/cf_svd_model.pkl",
            "models/cf_item_knn_model.pkl",
            "models/cf_user_knn_model.pkl"
        ]
        for model_path in cf_model_paths:
            if os.path.exists(model_path):
                models['cf'] = CollaborativeFiltering()
                models['cf'].load_model(model_path)
                logger.info(f"协同过滤模型加载成功: {model_path}")
                break
        
        if os.path.exists("models/content_based.pkl"):
            models['content'] = ContentBasedRecommender.load()
            logger.info("内容推荐模型加载成功")
        
        if os.path.exists("models/popularity.pkl"):
            models['popularity'] = PopularityRecommender()
            models['popularity'].load_model("models/popularity.pkl")
            logger.info("流行度模型加载成功")
        else:
            # 如果没有保存的流行度模型,使用训练数据创建一个
            if data_cache['train_data'] is not None:
                models['popularity'] = PopularityRecommender()
                models['popularity'].train(data_cache['train_data'])
                logger.info("流行度模型从训练数据创建成功")
        
        # 创建混合推荐器
        if models['cf'] and models['content']:
            models['hybrid'] = HybridRecommender.load_with_models(
                models['cf'], models['content']
            )
            logger.info("混合推荐模型创建成功")
        
        logger.info("所有模型初始化完成")
        
    except Exception as e:
        logger.error(f"模型初始化失败: {e}")
        raise


@app.route('/', methods=['GET'])
def index():
    """API首页 - 显示可用端点"""
    return jsonify({
        'name': '个性化推荐系统 API',
        'version': '1.0.0',
        'description': '基于ALS算法的电商推荐系统',
        'endpoints': {
            'health': {
                'url': '/api/health',
                'method': 'GET',
                'description': '健康检查'
            },
            'recommend': {
                'url': '/api/recommend/<user_id>',
                'method': 'GET',
                'params': {
                    'top_k': '推荐数量 (可选, 默认10)',
                    'algorithm': '算法类型: cf, content, hybrid, popularity (可选, 默认cf)'
                },
                'description': '为指定用户推荐商品',
                'example': '/api/recommend/12345?top_k=10&algorithm=cf'
            },
            'similar': {
                'url': '/api/similar/<item_id>',
                'method': 'GET',
                'params': 'top_k (可选, 默认10)',
                'description': '查找相似商品',
                'example': '/api/similar/67890?top_k=10'
            },
            'popular': {
                'url': '/api/popular',
                'method': 'GET',
                'params': 'top_k (可选, 默认100)',
                'description': '获取热门商品',
                'example': '/api/popular?top_k=20'
            },
            'batch_recommend': {
                'url': '/api/batch_recommend',
                'method': 'POST',
                'body': {'user_ids': [123, 456], 'top_k': 10},
                'description': '批量为多个用户推荐'
            },
            'stats': {
                'url': '/api/stats',
                'method': 'GET',
                'description': '获取系统统计信息'
            }
        },
        'status': 'running'
    })


@app.route('/api/health', methods=['GET'])
def health_check():
    """健康检查"""
    return jsonify({
        'status': 'ok',
        'models_loaded': {
            'cf': models['cf'] is not None,
            'content': models['content'] is not None,
            'hybrid': models['hybrid'] is not None,
            'popularity': models['popularity'] is not None
        }
    })


@app.route('/api/recommend/<int:user_id>', methods=['GET'])
def recommend_for_user(user_id: int):
    """
    为用户生成推荐
    
    Query Parameters:
        - top_k: 推荐数量 (默认: 10)
        - algorithm: 算法类型 (cf, content, hybrid, popularity) (默认: cf)
    """
    try:
        top_k = int(request.args.get('top_k', 10))
        algorithm = request.args.get('algorithm', 'cf')  # 默认使用协同过滤
        
        # 获取用户已交互商品
        known_items = data_cache['user_items'].get(user_id, [])
        
        recommendations = None
        used_algorithm = algorithm
        
        # 根据算法选择模型,如果失败则降级
        if algorithm == 'cf' and models['cf']:
            try:
                recommendations = models['cf'].recommend_for_user(
                    user_id, data_cache['all_items'], top_k, exclude_known=True
                )
            except Exception as e:
                logger.warning(f"协同过滤失败: {e}, 降级到流行度推荐")
                used_algorithm = 'popularity'
        
        elif algorithm == 'content' and models['content']:
            try:
                recommendations = models['content'].recommend_for_user(
                    user_id, data_cache['all_items'], top_k, 
                    exclude_known=True, known_items=known_items
                )
            except Exception as e:
                logger.warning(f"内容推荐失败: {e}, 降级到流行度推荐")
                used_algorithm = 'popularity'
        
        elif algorithm == 'hybrid' and models['hybrid']:
            try:
                recommendations = models['hybrid'].recommend_for_user(
                    user_id, data_cache['all_items'], top_k,
                    exclude_known=True, known_items=known_items
                )
            except Exception as e:
                logger.warning(f"混合推荐失败: {e}, 降级到流行度推荐")
                used_algorithm = 'popularity'
        
        elif algorithm == 'popularity' and models['popularity']:
            recommendations = models['popularity'].recommend_for_user(
                user_id, data_cache['all_items'], top_k, 
                exclude_known=True, user_history=known_items
            )
            used_algorithm = 'popularity'
        
        # 如果主算法不可用或失败,降级到流行度推荐
        if recommendations is None or len(recommendations) == 0:
            if models['popularity']:
                logger.warning(f"主算法 {algorithm} 不可用,使用流行度推荐")
                recommendations = models['popularity'].recommend_for_user(
                    user_id, data_cache['all_items'], top_k,
                    exclude_known=True, user_history=known_items
                )
                used_algorithm = 'popularity'
            else:
                return jsonify({
                    'error': f'所有推荐算法都不可用。请先训练模型。'
                }), 503
        
        # 格式化返回结果
        result = {
            'user_id': user_id,
            'algorithm': used_algorithm,
            'requested_algorithm': algorithm,
            'recommendations': [
                {'item_id': int(item_id), 'score': float(score)}
                for item_id, score in recommendations
            ]
        }
        
        return jsonify(result)
        
    except Exception as e:
        logger.error(f"推荐失败: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/similar/<int:item_id>', methods=['GET'])
def get_similar_items(item_id: int):
    """
    获取相似商品
    
    Query Parameters:
        - top_k: 返回数量 (默认: 10)
        - algorithm: 算法类型 (cf, content, hybrid) (默认: content)
    """
    try:
        top_k = int(request.args.get('top_k', 10))
        algorithm = request.args.get('algorithm', 'content')
        
        if algorithm == 'cf' and models['cf']:
            similar_items = models['cf'].get_similar_items(item_id, top_k)
        elif algorithm == 'content' and models['content']:
            similar_items = models['content'].get_similar_items(item_id, top_k)
        elif algorithm == 'hybrid' and models['hybrid']:
            similar_items = models['hybrid'].get_similar_items(item_id, top_k)
        else:
            return jsonify({
                'error': f'算法 {algorithm} 不可用或模型未加载'
            }), 400
        
        result = {
            'item_id': item_id,
            'algorithm': algorithm,
            'similar_items': [
                {'item_id': int(sim_id), 'similarity': float(score)}
                for sim_id, score in similar_items
            ]
        }
        
        return jsonify(result)
        
    except Exception as e:
        logger.error(f"获取相似商品失败: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/popular', methods=['GET'])
def get_popular_items():
    """
    获取热门商品
    
    Query Parameters:
        - top_k: 返回数量 (默认: 20)
    """
    try:
        top_k = int(request.args.get('top_k', 20))
        
        if not models['popularity']:
            return jsonify({'error': '流行度模型未加载'}), 400
        
        popular_items = models['popularity'].get_popular_items(top_k)
        
        result = {
            'popular_items': [
                {'item_id': int(item_id), 'score': float(score)}
                for item_id, score in popular_items
            ]
        }
        
        return jsonify(result)
        
    except Exception as e:
        logger.error(f"获取热门商品失败: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/batch_recommend', methods=['POST'])
def batch_recommend():
    """
    批量推荐
    
    Request Body:
        {
            "user_ids": [1, 2, 3, ...],
            "top_k": 10,
            "algorithm": "hybrid"
        }
    """
    try:
        data = request.get_json()
        user_ids = data.get('user_ids', [])
        top_k = data.get('top_k', 10)
        algorithm = data.get('algorithm', 'hybrid')
        
        if not user_ids:
            return jsonify({'error': '未提供用户ID列表'}), 400
        
        # 选择模型
        if algorithm == 'hybrid' and models['hybrid']:
            model = models['hybrid']
        elif algorithm == 'cf' and models['cf']:
            model = models['cf']
        else:
            return jsonify({'error': f'算法 {algorithm} 不可用'}), 400
        
        # 批量推荐
        recommendations = model.recommend_batch(
            user_ids, data_cache['all_items'], top_k
        )
        
        # 格式化结果
        result = {
            'algorithm': algorithm,
            'recommendations': {
                int(user_id): [
                    {'item_id': int(item_id), 'score': float(score)}
                    for item_id, score in recs
                ]
                for user_id, recs in recommendations.items()
            }
        }
        
        return jsonify(result)
        
    except Exception as e:
        logger.error(f"批量推荐失败: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/stats', methods=['GET'])
def get_stats():
    """获取系统统计信息"""
    try:
        stats = {
            'total_items': len(data_cache['all_items']),
            'total_users': len(data_cache['user_items']),
            'models': {
                'cf': 'loaded' if models['cf'] else 'not loaded',
                'content': 'loaded' if models['content'] else 'not loaded',
                'hybrid': 'loaded' if models['hybrid'] else 'not loaded',
                'popularity': 'loaded' if models['popularity'] else 'not loaded'
            }
        }
        
        return jsonify(stats)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


def run_api(host='0.0.0.0', port=5000, debug=False):
    """启动API服务"""
    logger.info(f"启动API服务 at http://{host}:{port}")
    app.run(host=host, port=port, debug=debug)


if __name__ == "__main__":
    # 配置日志
    logger.add("logs/api.log", rotation="100 MB")
    
    # 初始化模型
    initialize_models()
    
    # 启动服务
    config = load_config()
    api_config = config.get('api', {})
    
    run_api(
        host=api_config.get('host', '0.0.0.0'),
        port=api_config.get('port', 5000),
        debug=api_config.get('debug', False)
    )
