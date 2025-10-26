"""协同过滤推荐模块 - Python 3.13+兼容版本"""
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Tuple, Dict
from loguru import logger
import joblib

class ALSModel:
    def __init__(self, factors=50, regularization=0.01, iterations=15):
        self.factors = factors
        self.regularization = regularization
        self.iterations = iterations
        self.user_factors = None
        self.item_factors = None
    
    def fit(self, user_item_matrix: csr_matrix):
        """训练ALS模型 - 使用稀疏矩阵优化"""
        n_users, n_items = user_item_matrix.shape
        logger.info(f"ALS训练: {n_users}用户 × {n_items}物品")
        
        # 初始化用户和物品因子矩阵
        np.random.seed(42)
        self.user_factors = np.random.normal(0, 0.1, (n_users, self.factors))
        self.item_factors = np.random.normal(0, 0.1, (n_items, self.factors))
        
        # 预计算正则化项
        lambda_eye = self.regularization * np.eye(self.factors)
        
        for iteration in range(self.iterations):
            # 更新user factors (使用稀疏矩阵)
            YtY = self.item_factors.T @ self.item_factors
            for u in range(n_users):
                # 获取用户u的非零项
                items_u = user_item_matrix[u].indices
                ratings_u = user_item_matrix[u].data
                
                if len(items_u) > 0:
                    Y_u = self.item_factors[items_u]
                    # 解最小二乘问题
                    A = YtY + lambda_eye
                    b = Y_u.T @ ratings_u
                    self.user_factors[u] = np.linalg.solve(A, b)
            
            # 更新item factors (使用稀疏矩阵转置)
            XtX = self.user_factors.T @ self.user_factors
            user_item_T = user_item_matrix.T.tocsr()
            for i in range(n_items):
                # 获取物品i的非零项
                users_i = user_item_T[i].indices
                ratings_i = user_item_T[i].data
                
                if len(users_i) > 0:
                    X_i = self.user_factors[users_i]
                    # 解最小二乘问题
                    A = XtX + lambda_eye
                    b = X_i.T @ ratings_i
                    self.item_factors[i] = np.linalg.solve(A, b)
            
            if (iteration + 1) % 5 == 0:
                logger.info(f"ALS Iteration {iteration + 1}/{self.iterations}")
    
    def predict(self, user_idx: int, item_idx: int = None):
        """预测评分"""
        if item_idx is None:
            return self.user_factors[user_idx] @ self.item_factors.T
        return self.user_factors[user_idx] @ self.item_factors[item_idx]

class SVDModel:
    def __init__(self, n_factors=50):
        self.n_factors = n_factors
        self.user_factors = None
        self.item_factors = None
        self.sigma = None
    
    def fit(self, user_item_matrix: csr_matrix):
        U, sigma, Vt = svds(user_item_matrix.astype(float), k=self.n_factors)
        self.user_factors = U
        self.sigma = np.diag(sigma)
        self.item_factors = Vt.T
        logger.info(f"SVD训练完成: {self.n_factors}因子")
    
    def predict(self, user_idx: int, item_idx: int = None):
        if item_idx is None:
            return self.user_factors[user_idx] @ self.sigma @ self.item_factors.T
        return self.user_factors[user_idx] @ self.sigma @ self.item_factors[item_idx]

class ItemKNNModel:
    def __init__(self, k=20):
        self.k = k
        self.similarity_matrix = None
    
    def fit(self, user_item_matrix: csr_matrix):
        item_user_matrix = user_item_matrix.T.tocsr()
        self.similarity_matrix = cosine_similarity(item_user_matrix, dense_output=False)
        logger.info(f"ItemKNN相似度矩阵: {self.similarity_matrix.shape}")
    
    def predict(self, user_idx: int, user_item_matrix: csr_matrix, item_idx: int = None):
        user_items = user_item_matrix[user_idx].toarray().flatten()
        if item_idx is None:
            predictions = np.zeros(user_item_matrix.shape[1])
            for i in range(user_item_matrix.shape[1]):
                if user_items[i] == 0:
                    similar_items = self.similarity_matrix[i].toarray().flatten()
                    top_k_idx = np.argsort(similar_items)[::-1][:self.k]
                    weights = similar_items[top_k_idx]
                    ratings = user_items[top_k_idx]
                    if weights.sum() > 0:
                        predictions[i] = (weights * ratings).sum() / weights.sum()
            return predictions
        else:
            similar_items = self.similarity_matrix[item_idx].toarray().flatten()
            top_k_idx = np.argsort(similar_items)[::-1][:self.k]
            weights = similar_items[top_k_idx]
            ratings = user_items[top_k_idx]
            if weights.sum() > 0:
                return (weights * ratings).sum() / weights.sum()
            return 0.0
class UserKNNModel:
    def __init__(self, k=20):
        self.k = k
        self.similarity_matrix = None
    
    def fit(self, user_item_matrix: csr_matrix):
        self.similarity_matrix = cosine_similarity(user_item_matrix, dense_output=False)
        logger.info(f"UserKNN相似度矩阵: {self.similarity_matrix.shape}")
    
    def predict(self, user_idx: int, user_item_matrix: csr_matrix, item_idx: int = None):
        similar_users = self.similarity_matrix[user_idx].toarray().flatten()
        top_k_idx = np.argsort(similar_users)[::-1][1:self.k+1]
        if item_idx is None:
            weights = similar_users[top_k_idx].reshape(-1, 1)
            ratings = user_item_matrix[top_k_idx].toarray()
            if weights.sum() > 0:
                return (weights * ratings).sum(axis=0) / weights.sum()
            return np.zeros(user_item_matrix.shape[1])
        else:
            weights = similar_users[top_k_idx]
            ratings = user_item_matrix[top_k_idx, item_idx].toarray().flatten()
            if weights.sum() > 0:
                return (weights * ratings).sum() / weights.sum()
            return 0.0

class CollaborativeFiltering:
    def __init__(self, algorithm='als', **kwargs):
        self.algorithm = algorithm.lower()
        self.model = None
        self.user_item_matrix = None
        self.user_mapping = None
        self.item_mapping = None
        if self.algorithm == 'als':
            self.model = ALSModel(factors=kwargs.get('factors', 50), regularization=kwargs.get('regularization', 0.01), iterations=kwargs.get('iterations', 15))
        elif self.algorithm == 'svd':
            self.model = SVDModel(n_factors=kwargs.get('n_factors', 50))
        elif self.algorithm == 'item_knn':
            self.model = ItemKNNModel(k=kwargs.get('k', 20))
        elif self.algorithm == 'user_knn':
            self.model = UserKNNModel(k=kwargs.get('k', 20))
        else:
            raise ValueError(f"不支持的算法: {algorithm}")
        logger.info(f"初始化协同过滤: {self.algorithm.upper()}")
    
    def _create_sparse_matrix(self, interactions: pd.DataFrame) -> csr_matrix:
        unique_users = interactions['user_id'].unique()
        unique_items = interactions['item_id'].unique()
        self.user_mapping = {uid: idx for idx, uid in enumerate(unique_users)}
        self.item_mapping = {iid: idx for idx, iid in enumerate(unique_items)}
        self.user_id_map = {idx: uid for uid, idx in self.user_mapping.items()}
        self.item_id_map = {idx: iid for iid, idx in self.item_mapping.items()}
        row = interactions['user_id'].map(self.user_mapping).values
        col = interactions['item_id'].map(self.item_mapping).values
        data = interactions.get('rating', pd.Series(np.ones(len(interactions)))).values
        sparse_matrix = csr_matrix((data, (row, col)), shape=(len(unique_users), len(unique_items)))
        logger.info(f"稀疏矩阵: {sparse_matrix.shape}, 稀疏度: {1 - sparse_matrix.nnz / (sparse_matrix.shape[0] * sparse_matrix.shape[1]):.4f}")
        return sparse_matrix
    
    def train(self, train_data: pd.DataFrame):
        logger.info(f"训练 {self.algorithm.upper()} ...")
        self.user_item_matrix = self._create_sparse_matrix(train_data)
        self.model.fit(self.user_item_matrix)
        logger.success(f"{self.algorithm.upper()} 训练完成")
    
    def predict(self, user_id: int, item_id: int) -> float:
        if user_id not in self.user_mapping or item_id not in self.item_mapping:
            return 0.0
        user_idx = self.user_mapping[user_id]
        item_idx = self.item_mapping[item_id]
        if self.algorithm in ['item_knn', 'user_knn']:
            return self.model.predict(user_idx, self.user_item_matrix, item_idx)
        return float(self.model.predict(user_idx, item_idx))
    
    def recommend_for_user(self, user_id: int, item_ids: List[int] = None, top_k: int = 10, exclude_known: bool = True) -> List[Tuple[int, float]]:
        if user_id not in self.user_mapping:
            return []
        user_idx = self.user_mapping[user_id]
        if self.algorithm in ['item_knn', 'user_knn']:
            scores = self.model.predict(user_idx, self.user_item_matrix)
        else:
            scores = self.model.predict(user_idx)
        if exclude_known:
            interacted = self.user_item_matrix[user_idx].toarray().flatten()
            scores = scores * (interacted == 0)
        if item_ids:
            item_indices = [self.item_mapping[iid] for iid in item_ids if iid in self.item_mapping]
            mask = np.ones_like(scores, dtype=bool)
            mask[item_indices] = False
            scores[mask] = -np.inf
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(self.item_id_map[idx], float(scores[idx])) for idx in top_indices if scores[idx] > 0]
    
    def get_similar_items(self, item_id: int, top_k: int = 10) -> List[Tuple[int, float]]:
        if item_id not in self.item_mapping:
            return []
        item_idx = self.item_mapping[item_id]
        if self.algorithm == 'item_knn':
            similarities = self.model.similarity_matrix[item_idx].toarray().flatten()
        elif self.algorithm in ['als', 'svd']:
            item_vector = self.model.item_factors[item_idx].reshape(1, -1)
            similarities = cosine_similarity(item_vector, self.model.item_factors).flatten()
        else:
            return []
        similarities[item_idx] = -1
        top_indices = np.argsort(similarities)[::-1][:top_k]
        return [(self.item_id_map[idx], float(similarities[idx])) for idx in top_indices if similarities[idx] > 0]
    
    def save_model(self, filepath: str):
        joblib.dump({'algorithm': self.algorithm, 'model': self.model, 'user_mapping': self.user_mapping, 'item_mapping': self.item_mapping, 'user_id_map': self.user_id_map, 'item_id_map': self.item_id_map, 'user_item_matrix': self.user_item_matrix}, filepath)
        logger.success(f"模型已保存: {filepath}")
    
    def load_model(self, filepath: str):
        data = joblib.load(filepath)
        self.algorithm = data['algorithm']
        self.model = data['model']
        self.user_mapping = data['user_mapping']
        self.item_mapping = data['item_mapping']
        self.user_id_map = data['user_id_map']
        self.item_id_map = data['item_id_map']
        self.user_item_matrix = data['user_item_matrix']
        logger.success(f"模型已加载: {filepath}")
    
    def get_model_info(self) -> Dict:
        info = {'algorithm': self.algorithm, 'n_users': len(self.user_mapping) if self.user_mapping else 0, 'n_items': len(self.item_mapping) if self.item_mapping else 0}
        if self.user_item_matrix is not None:
            info['sparsity'] = 1 - self.user_item_matrix.nnz / (self.user_item_matrix.shape[0] * self.user_item_matrix.shape[1])
            info['n_interactions'] = self.user_item_matrix.nnz
        return info


class PopularityRecommender:
    """基于流行度的推荐器 - 作为冷启动备选方案"""
    
    def __init__(self):
        self.item_popularity = None
        self.item_scores = None
        
    def train(self, train_data: pd.DataFrame):
        """
        训练流行度模型
        
        Args:
            train_data: 包含user_id, item_id的DataFrame
        """
        logger.info("训练流行度推荐模型...")
        
        # 计算物品流行度(交互次数)
        self.item_popularity = train_data.groupby('item_id').size().reset_index(name='popularity')
        
        # 如果有评分,加权计算
        if 'rating' in train_data.columns:
            weighted_pop = train_data.groupby('item_id').agg({
                'user_id': 'count',  # 交互次数
                'rating': 'mean'      # 平均评分
            }).reset_index()
            weighted_pop.columns = ['item_id', 'count', 'avg_rating']
            # 综合得分: 交互次数 * 平均评分
            weighted_pop['score'] = weighted_pop['count'] * weighted_pop['avg_rating']
            self.item_scores = weighted_pop[['item_id', 'score']].sort_values('score', ascending=False)
        else:
            self.item_scores = self.item_popularity.sort_values('popularity', ascending=False)
            self.item_scores.columns = ['item_id', 'score']
        
        logger.success(f"流行度模型训练完成: {len(self.item_scores)}个物品")
    
    def recommend_for_user(self, user_id: int, item_ids: List[int] = None, 
                          top_k: int = 10, exclude_known: bool = True,
                          user_history: List[int] = None) -> List[Tuple[int, float]]:
        """
        为用户推荐流行物品
        
        Args:
            user_id: 用户ID (此模型不使用,保持接口一致)
            item_ids: 候选物品列表(可选)
            top_k: 推荐数量
            exclude_known: 是否排除用户已交互物品
            user_history: 用户历史交互物品列表
            
        Returns:
            [(item_id, score), ...]
        """
        if self.item_scores is None:
            logger.warning("模型未训练")
            return []
        
        recommendations = self.item_scores.copy()
        
        # 过滤已交互物品
        if exclude_known and user_history:
            recommendations = recommendations[~recommendations['item_id'].isin(user_history)]
        
        # 过滤候选物品
        if item_ids:
            recommendations = recommendations[recommendations['item_id'].isin(item_ids)]
        
        # 返回top-K
        top_recs = recommendations.head(top_k)
        return list(zip(top_recs['item_id'].values, top_recs['score'].values))
    
    def get_popular_items(self, top_k: int = 100) -> List[Tuple[int, float]]:
        """获取最流行的物品"""
        if self.item_scores is None:
            return []
        top_items = self.item_scores.head(top_k)
        return list(zip(top_items['item_id'].values, top_items['score'].values))
    
    def save_model(self, filepath: str):
        """保存模型"""
        model_data = {
            'item_popularity': self.item_popularity,
            'item_scores': self.item_scores
        }
        joblib.dump(model_data, filepath)
        logger.success(f"流行度模型已保存: {filepath}")
    
    def load_model(self, filepath: str):
        """加载模型"""
        model_data = joblib.load(filepath)
        self.item_popularity = model_data['item_popularity']
        self.item_scores = model_data['item_scores']
        logger.success(f"流行度模型已加载: {filepath}")
