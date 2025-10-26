"""
基于内容的推荐算法模块
基于商品特征和用户历史行为进行推荐
"""

import os
import pandas as pd
import numpy as np
from typing import List, Dict, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from scipy.sparse import csr_matrix
from loguru import logger
import joblib


class ContentBasedRecommender:
    """基于内容的推荐器"""
    
    def __init__(self, similarity_metric='cosine'):
        """
        初始化基于内容的推荐器
        
        Args:
            similarity_metric: 相似度度量方法
        """
        self.similarity_metric = similarity_metric
        self.item_features = None
        self.item_similarity_matrix = None
        self.item_to_idx = {}
        self.idx_to_item = {}
        self.user_profiles = {}
        
        logger.info(f"初始化基于内容的推荐器 (相似度: {similarity_metric})")
    
    def prepare_item_features(self, item_properties: pd.DataFrame) -> pd.DataFrame:
        """
        准备商品特征矩阵
        
        Args:
            item_properties: 商品属性数据
            
        Returns:
            商品特征DataFrame
        """
        logger.info("准备商品特征...")
        
        # 将商品属性转换为特征向量
        # 每个商品的属性值拼接成文本
        item_texts = item_properties.groupby('itemid').apply(
            lambda x: ' '.join([f"{row['property']}_{row['value']}" 
                               for _, row in x.iterrows()])
        ).reset_index()
        item_texts.columns = ['itemid', 'features']
        
        logger.info(f"处理了 {len(item_texts)} 个商品的特征")
        
        return item_texts
    
    def build_feature_matrix(self, item_texts: pd.DataFrame):
        """
        构建商品特征矩阵（TF-IDF）
        
        Args:
            item_texts: 商品文本特征
        """
        logger.info("构建TF-IDF特征矩阵...")
        
        # 创建ID映射
        unique_items = item_texts['itemid'].unique()
        self.item_to_idx = {item: idx for idx, item in enumerate(unique_items)}
        self.idx_to_item = {idx: item for item, idx in self.item_to_idx.items()}
        
        # TF-IDF向量化
        vectorizer = TfidfVectorizer(
            max_features=1000,
            min_df=2,
            max_df=0.8,
            ngram_range=(1, 2)
        )
        
        self.item_features = vectorizer.fit_transform(item_texts['features'])
        
        logger.info(f"特征矩阵形状: {self.item_features.shape}")
    
    def compute_item_similarity(self):
        """计算商品相似度矩阵"""
        logger.info("计算商品相似度矩阵...")
        
        if self.similarity_metric == 'cosine':
            self.item_similarity_matrix = cosine_similarity(self.item_features)
        else:
            raise ValueError(f"不支持的相似度度量: {self.similarity_metric}")
        
        logger.info(f"相似度矩阵形状: {self.item_similarity_matrix.shape}")
    
    def build_user_profiles(self, interactions: pd.DataFrame):
        """
        构建用户画像（基于用户的历史交互）
        
        Args:
            interactions: 用户-物品交互数据
        """
        logger.info("构建用户画像...")
        
        for user_id in interactions['user_id'].unique():
            user_items = interactions[interactions['user_id'] == user_id]
            
            # 获取用户交互过的商品的特征
            item_indices = [self.item_to_idx[item] 
                          for item in user_items['item_id'] 
                          if item in self.item_to_idx]
            
            if not item_indices:
                continue
            
            # 用户画像 = 交互商品特征的加权平均
            weights = user_items[user_items['item_id'].isin(
                [self.idx_to_item[idx] for idx in item_indices]
            )]['rating'].values
            
            # 归一化权重
            weights = weights / weights.sum()
            
            # 计算加权平均特征向量
            user_feature_matrix = self.item_features[item_indices].toarray()
            user_profile = np.average(user_feature_matrix, axis=0, weights=weights)
            
            self.user_profiles[user_id] = user_profile
        
        logger.info(f"构建了 {len(self.user_profiles)} 个用户画像")
    
    def train(self, item_properties: pd.DataFrame, interactions: pd.DataFrame):
        """
        训练模型
        
        Args:
            item_properties: 商品属性数据
            interactions: 交互数据
        """
        logger.info("训练基于内容的推荐模型...")
        
        # 准备特征
        item_texts = self.prepare_item_features(item_properties)
        
        # 构建特征矩阵
        self.build_feature_matrix(item_texts)
        
        # 计算商品相似度
        self.compute_item_similarity()
        
        # 构建用户画像
        self.build_user_profiles(interactions)
        
        logger.info("模型训练完成")
    
    def get_similar_items(self, item_id: int, top_k: int = 10) -> List[Tuple[int, float]]:
        """
        获取相似商品
        
        Args:
            item_id: 商品ID
            top_k: 返回Top K
            
        Returns:
            [(item_id, similarity), ...]
        """
        if item_id not in self.item_to_idx:
            logger.warning(f"商品 {item_id} 不在特征库中")
            return []
        
        item_idx = self.item_to_idx[item_id]
        similarities = self.item_similarity_matrix[item_idx]
        
        # 获取Top K（排除自己）
        similar_indices = np.argsort(similarities)[::-1][1:top_k+1]
        
        similar_items = [
            (self.idx_to_item[idx], float(similarities[idx]))
            for idx in similar_indices
        ]
        
        return similar_items
    
    def recommend_for_user(self, user_id: int, candidate_items: List[int],
                          top_k: int = 10, exclude_known: bool = True,
                          known_items: List[int] = None) -> List[Tuple[int, float]]:
        """
        为用户生成推荐
        
        Args:
            user_id: 用户ID
            candidate_items: 候选商品列表
            top_k: 返回Top K
            exclude_known: 是否排除已知商品
            known_items: 用户已交互的商品列表
            
        Returns:
            [(item_id, score), ...]
        """
        if user_id not in self.user_profiles:
            logger.warning(f"用户 {user_id} 没有画像，无法推荐")
            return []
        
        user_profile = self.user_profiles[user_id]
        
        # 过滤已知商品
        if exclude_known and known_items:
            candidate_items = [item for item in candidate_items 
                             if item not in known_items]
        
        # 计算候选商品与用户画像的相似度
        scores = []
        for item_id in candidate_items:
            if item_id not in self.item_to_idx:
                continue
            
            item_idx = self.item_to_idx[item_id]
            item_feature = self.item_features[item_idx].toarray().flatten()
            
            # 计算余弦相似度
            similarity = np.dot(user_profile, item_feature) / (
                np.linalg.norm(user_profile) * np.linalg.norm(item_feature) + 1e-10
            )
            
            scores.append((item_id, float(similarity)))
        
        # 排序
        scores.sort(key=lambda x: x[1], reverse=True)
        
        return scores[:top_k]
    
    def recommend_based_on_items(self, item_ids: List[int], top_k: int = 10) -> List[Tuple[int, float]]:
        """
        基于一组商品推荐相似商品
        
        Args:
            item_ids: 商品ID列表
            top_k: 返回Top K
            
        Returns:
            [(item_id, score), ...]
        """
        # 获取所有相似商品
        all_similar = {}
        
        for item_id in item_ids:
            similar_items = self.get_similar_items(item_id, top_k=50)
            for sim_item, score in similar_items:
                if sim_item not in item_ids:  # 排除输入商品
                    if sim_item in all_similar:
                        all_similar[sim_item] += score
                    else:
                        all_similar[sim_item] = score
        
        # 排序
        recommendations = sorted(all_similar.items(), key=lambda x: x[1], reverse=True)
        
        return recommendations[:top_k]
    
    def save(self, filepath: str = "models/content_based.pkl"):
        """保存模型"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        model_data = {
            'item_features': self.item_features,
            'item_similarity_matrix': self.item_similarity_matrix,
            'item_to_idx': self.item_to_idx,
            'idx_to_item': self.idx_to_item,
            'user_profiles': self.user_profiles,
            'similarity_metric': self.similarity_metric
        }
        
        joblib.dump(model_data, filepath)
        logger.info(f"模型已保存到 {filepath}")
    
    @classmethod
    def load(cls, filepath: str = "models/content_based.pkl"):
        """加载模型"""
        logger.info(f"从 {filepath} 加载模型...")
        
        model_data = joblib.load(filepath)
        
        instance = cls(similarity_metric=model_data['similarity_metric'])
        instance.item_features = model_data['item_features']
        instance.item_similarity_matrix = model_data['item_similarity_matrix']
        instance.item_to_idx = model_data['item_to_idx']
        instance.idx_to_item = model_data['idx_to_item']
        instance.user_profiles = model_data['user_profiles']
        
        logger.info("模型加载完成")
        
        return instance


if __name__ == "__main__":
    from data_loader import DataLoader
    from data_preprocessor import DataPreprocessor
    
    # 加载数据
    loader = DataLoader()
    _, item_props, _ = loader.load_all()
    
    preprocessor = DataPreprocessor()
    data = preprocessor.load_processed_data()
    
    # 训练模型
    cb_model = ContentBasedRecommender()
    cb_model.train(item_props, data['train_data'])
    
    # 保存
    cb_model.save()
    
    # 测试推荐
    user_id = data['train_data']['user_id'].iloc[0]
    all_items = data['train_data']['item_id'].unique().tolist()
    recommendations = cb_model.recommend_for_user(user_id, all_items, top_k=10)
    
    print(f"\n为用户 {user_id} 的推荐:")
    for item_id, score in recommendations:
        print(f"  商品 {item_id}: {score:.4f}")
