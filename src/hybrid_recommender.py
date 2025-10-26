"""
混合推荐系统模块
结合多种推荐算法的混合推荐引擎
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Tuple
from loguru import logger
import joblib
import os


class HybridRecommender:
    """混合推荐系统"""
    
    def __init__(self, cf_model=None, content_model=None, 
                 cf_weight=0.6, content_weight=0.4, strategy='weighted'):
        """
        初始化混合推荐系统
        
        Args:
            cf_model: 协同过滤模型
            content_model: 基于内容的模型
            cf_weight: 协同过滤权重
            content_weight: 内容推荐权重
            strategy: 混合策略 ('weighted', 'switching', 'cascade')
        """
        self.cf_model = cf_model
        self.content_model = content_model
        self.cf_weight = cf_weight
        self.content_weight = content_weight
        self.strategy = strategy
        
        logger.info(f"初始化混合推荐系统 (策略: {strategy}, CF权重: {cf_weight}, 内容权重: {content_weight})")
    
    def _weighted_hybrid(self, cf_recs: List[Tuple[int, float]], 
                        content_recs: List[Tuple[int, float]],
                        top_k: int) -> List[Tuple[int, float]]:
        """
        加权混合策略
        
        Args:
            cf_recs: 协同过滤推荐结果
            content_recs: 内容推荐结果
            top_k: 返回Top K
            
        Returns:
            混合推荐结果
        """
        # 转换为字典
        cf_scores = {item: score for item, score in cf_recs}
        content_scores = {item: score for item, score in content_recs}
        
        # 归一化分数
        if cf_scores:
            cf_max = max(cf_scores.values())
            cf_min = min(cf_scores.values())
            if cf_max > cf_min:
                cf_scores = {k: (v - cf_min) / (cf_max - cf_min) 
                           for k, v in cf_scores.items()}
        
        if content_scores:
            content_max = max(content_scores.values())
            content_min = min(content_scores.values())
            if content_max > content_min:
                content_scores = {k: (v - content_min) / (content_max - content_min) 
                                for k, v in content_scores.items()}
        
        # 合并并计算加权分数
        all_items = set(cf_scores.keys()) | set(content_scores.keys())
        hybrid_scores = {}
        
        for item in all_items:
            cf_score = cf_scores.get(item, 0)
            content_score = content_scores.get(item, 0)
            hybrid_scores[item] = (self.cf_weight * cf_score + 
                                  self.content_weight * content_score)
        
        # 排序
        sorted_items = sorted(hybrid_scores.items(), key=lambda x: x[1], reverse=True)
        
        return sorted_items[:top_k]
    
    def _switching_hybrid(self, user_id: int, cf_recs: List[Tuple[int, float]], 
                         content_recs: List[Tuple[int, float]],
                         top_k: int, threshold: float = 0.5) -> List[Tuple[int, float]]:
        """
        切换混合策略（根据用户特征选择算法）
        
        Args:
            user_id: 用户ID
            cf_recs: 协同过滤推荐结果
            content_recs: 内容推荐结果
            top_k: 返回Top K
            threshold: 切换阈值
            
        Returns:
            推荐结果
        """
        # 简单策略：如果CF有足够的推荐，使用CF；否则使用内容推荐
        if len(cf_recs) >= top_k and cf_recs[0][1] > threshold:
            return cf_recs[:top_k]
        else:
            return content_recs[:top_k]
    
    def _cascade_hybrid(self, cf_recs: List[Tuple[int, float]], 
                       content_recs: List[Tuple[int, float]],
                       top_k: int) -> List[Tuple[int, float]]:
        """
        级联混合策略（先使用CF，不足时用内容推荐补充）
        
        Args:
            cf_recs: 协同过滤推荐结果
            content_recs: 内容推荐结果
            top_k: 返回Top K
            
        Returns:
            推荐结果
        """
        recommendations = list(cf_recs)
        cf_items = {item for item, _ in cf_recs}
        
        # 如果CF推荐不足，用内容推荐补充
        if len(recommendations) < top_k:
            for item, score in content_recs:
                if item not in cf_items:
                    recommendations.append((item, score))
                    if len(recommendations) >= top_k:
                        break
        
        return recommendations[:top_k]
    
    def recommend_for_user(self, user_id: int, candidate_items: List[int],
                          top_k: int = 10, exclude_known: bool = True,
                          known_items: List[int] = None) -> List[Tuple[int, float]]:
        """
        为用户生成混合推荐
        
        Args:
            user_id: 用户ID
            candidate_items: 候选商品列表
            top_k: 返回Top K
            exclude_known: 是否排除已知商品
            known_items: 用户已交互的商品列表
            
        Returns:
            [(item_id, score), ...]
        """
        cf_recs = []
        content_recs = []
        
        # 获取协同过滤推荐
        if self.cf_model:
            try:
                cf_recs = self.cf_model.recommend_for_user(
                    user_id, candidate_items, top_k=top_k * 2, 
                    exclude_known=exclude_known
                )
            except Exception as e:
                logger.warning(f"协同过滤推荐失败: {e}")
        
        # 获取内容推荐
        if self.content_model:
            try:
                content_recs = self.content_model.recommend_for_user(
                    user_id, candidate_items, top_k=top_k * 2,
                    exclude_known=exclude_known, known_items=known_items
                )
            except Exception as e:
                logger.warning(f"内容推荐失败: {e}")
        
        # 应用混合策略
        if self.strategy == 'weighted':
            recommendations = self._weighted_hybrid(cf_recs, content_recs, top_k)
        elif self.strategy == 'switching':
            recommendations = self._switching_hybrid(user_id, cf_recs, content_recs, top_k)
        elif self.strategy == 'cascade':
            recommendations = self._cascade_hybrid(cf_recs, content_recs, top_k)
        else:
            raise ValueError(f"不支持的混合策略: {self.strategy}")
        
        return recommendations
    
    def recommend_batch(self, user_ids: List[int], candidate_items: List[int],
                       top_k: int = 10) -> Dict[int, List[Tuple[int, float]]]:
        """
        批量生成推荐
        
        Args:
            user_ids: 用户ID列表
            candidate_items: 候选商品列表
            top_k: 每个用户返回Top K
            
        Returns:
            {user_id: [(item_id, score), ...], ...}
        """
        logger.info(f"为 {len(user_ids)} 个用户生成混合推荐...")
        
        recommendations = {}
        for user_id in user_ids:
            recommendations[user_id] = self.recommend_for_user(
                user_id, candidate_items, top_k
            )
        
        return recommendations
    
    def get_similar_items(self, item_id: int, top_k: int = 10,
                         use_cf: bool = True, use_content: bool = True) -> List[Tuple[int, float]]:
        """
        获取相似商品（混合）
        
        Args:
            item_id: 商品ID
            top_k: 返回Top K
            use_cf: 是否使用协同过滤
            use_content: 是否使用内容推荐
            
        Returns:
            [(item_id, similarity), ...]
        """
        cf_similar = []
        content_similar = []
        
        # 协同过滤相似商品
        if use_cf and self.cf_model:
            try:
                cf_similar = self.cf_model.get_similar_items(item_id, top_k=top_k * 2)
            except Exception as e:
                logger.warning(f"CF获取相似商品失败: {e}")
        
        # 内容相似商品
        if use_content and self.content_model:
            try:
                content_similar = self.content_model.get_similar_items(item_id, top_k=top_k * 2)
            except Exception as e:
                logger.warning(f"内容获取相似商品失败: {e}")
        
        # 混合
        if cf_similar and content_similar:
            similar_items = self._weighted_hybrid(cf_similar, content_similar, top_k)
        elif cf_similar:
            similar_items = cf_similar[:top_k]
        else:
            similar_items = content_similar[:top_k]
        
        return similar_items
    
    def save(self, filepath: str = "models/hybrid.pkl"):
        """保存模型配置"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        config = {
            'cf_weight': self.cf_weight,
            'content_weight': self.content_weight,
            'strategy': self.strategy
        }
        
        joblib.dump(config, filepath)
        logger.info(f"混合模型配置已保存到 {filepath}")
    
    @classmethod
    def load_with_models(cls, cf_model, content_model, 
                        config_path: str = "models/hybrid.pkl"):
        """
        加载混合推荐器
        
        Args:
            cf_model: 协同过滤模型
            content_model: 内容推荐模型
            config_path: 配置文件路径
            
        Returns:
            HybridRecommender实例
        """
        if os.path.exists(config_path):
            config = joblib.load(config_path)
            logger.info(f"从 {config_path} 加载混合模型配置")
        else:
            config = {
                'cf_weight': 0.6,
                'content_weight': 0.4,
                'strategy': 'weighted'
            }
            logger.warning("配置文件不存在，使用默认配置")
        
        return cls(cf_model, content_model, **config)


if __name__ == "__main__":
    from collaborative_filtering import CollaborativeFiltering
    from content_based import ContentBasedRecommender
    from data_preprocessor import DataPreprocessor
    
    # 加载预处理数据
    preprocessor = DataPreprocessor()
    data = preprocessor.load_processed_data()
    
    # 加载模型
    cf_model = CollaborativeFiltering.load()
    content_model = ContentBasedRecommender.load()
    
    # 创建混合推荐器
    hybrid = HybridRecommender(cf_model, content_model, strategy='weighted')
    
    # 测试推荐
    user_id = data['train_data']['user_id'].iloc[0]
    all_items = data['train_data']['item_id'].unique().tolist()
    recommendations = hybrid.recommend_for_user(user_id, all_items, top_k=10)
    
    print(f"\n为用户 {user_id} 的混合推荐:")
    for item_id, score in recommendations:
        print(f"  商品 {item_id}: {score:.4f}")
    
    # 保存
    hybrid.save()
