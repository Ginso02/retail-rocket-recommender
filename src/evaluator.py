"""
推荐系统评估模块
实现各种评估指标：Precision, Recall, NDCG, MAP等
"""

import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Any
from collections import defaultdict
from loguru import logger


class RecommenderEvaluator:
    """推荐系统评估器"""
    
    def __init__(self):
        """初始化评估器"""
        self.metrics_history = []
    
    def precision_at_k(self, recommended: List[int], relevant: List[int], k: int = 10) -> float:
        """
        计算Precision@K
        
        Args:
            recommended: 推荐列表
            relevant: 相关商品列表（真实交互）
            k: 截断位置
            
        Returns:
            Precision@K 值
        """
        recommended_k = recommended[:k]
        relevant_set = set(relevant)
        
        hits = len([item for item in recommended_k if item in relevant_set])
        
        return hits / k if k > 0 else 0.0
    
    def recall_at_k(self, recommended: List[int], relevant: List[int], k: int = 10) -> float:
        """
        计算Recall@K
        
        Args:
            recommended: 推荐列表
            relevant: 相关商品列表
            k: 截断位置
            
        Returns:
            Recall@K 值
        """
        recommended_k = recommended[:k]
        relevant_set = set(relevant)
        
        if len(relevant_set) == 0:
            return 0.0
        
        hits = len([item for item in recommended_k if item in relevant_set])
        
        return hits / len(relevant_set)
    
    def f1_score_at_k(self, recommended: List[int], relevant: List[int], k: int = 10) -> float:
        """
        计算F1 Score@K
        
        Args:
            recommended: 推荐列表
            relevant: 相关商品列表
            k: 截断位置
            
        Returns:
            F1 Score@K 值
        """
        precision = self.precision_at_k(recommended, relevant, k)
        recall = self.recall_at_k(recommended, relevant, k)
        
        if precision + recall == 0:
            return 0.0
        
        return 2 * (precision * recall) / (precision + recall)
    
    def average_precision(self, recommended: List[int], relevant: List[int]) -> float:
        """
        计算Average Precision (AP)
        
        Args:
            recommended: 推荐列表
            relevant: 相关商品列表
            
        Returns:
            AP 值
        """
        relevant_set = set(relevant)
        
        if len(relevant_set) == 0:
            return 0.0
        
        hits = 0
        sum_precisions = 0.0
        
        for k, item in enumerate(recommended, 1):
            if item in relevant_set:
                hits += 1
                sum_precisions += hits / k
        
        return sum_precisions / len(relevant_set)
    
    def ndcg_at_k(self, recommended: List[int], relevant: List[int], k: int = 10) -> float:
        """
        计算Normalized Discounted Cumulative Gain@K
        
        Args:
            recommended: 推荐列表
            relevant: 相关商品列表
            k: 截断位置
            
        Returns:
            NDCG@K 值
        """
        recommended_k = recommended[:k]
        relevant_set = set(relevant)
        
        # 计算DCG
        dcg = 0.0
        for i, item in enumerate(recommended_k, 1):
            if item in relevant_set:
                dcg += 1.0 / np.log2(i + 1)
        
        # 计算IDCG（理想情况下的DCG）
        idcg = 0.0
        for i in range(min(len(relevant), k)):
            idcg += 1.0 / np.log2(i + 2)
        
        if idcg == 0:
            return 0.0
        
        return dcg / idcg
    
    def hit_rate_at_k(self, recommended: List[int], relevant: List[int], k: int = 10) -> float:
        """
        计算Hit Rate@K（是否命中）
        
        Args:
            recommended: 推荐列表
            relevant: 相关商品列表
            k: 截断位置
            
        Returns:
            1.0 如果命中, 0.0 如果未命中
        """
        recommended_k = recommended[:k]
        relevant_set = set(relevant)
        
        for item in recommended_k:
            if item in relevant_set:
                return 1.0
        
        return 0.0
    
    def mrr(self, recommended: List[int], relevant: List[int]) -> float:
        """
        计算Mean Reciprocal Rank
        
        Args:
            recommended: 推荐列表
            relevant: 相关商品列表
            
        Returns:
            MRR 值
        """
        relevant_set = set(relevant)
        
        for rank, item in enumerate(recommended, 1):
            if item in relevant_set:
                return 1.0 / rank
        
        return 0.0
    
    def coverage(self, all_recommendations: List[List[int]], total_items: int) -> float:
        """
        计算推荐覆盖率
        
        Args:
            all_recommendations: 所有用户的推荐列表
            total_items: 总商品数
            
        Returns:
            覆盖率
        """
        recommended_items = set()
        for recs in all_recommendations:
            recommended_items.update(recs)
        
        return len(recommended_items) / total_items if total_items > 0 else 0.0
    
    def diversity(self, recommended: List[int], item_similarity_matrix: np.ndarray,
                  item_to_idx: Dict[int, int]) -> float:
        """
        计算推荐列表的多样性（平均相似度的倒数）
        
        Args:
            recommended: 推荐列表
            item_similarity_matrix: 商品相似度矩阵
            item_to_idx: 商品ID到索引的映射
            
        Returns:
            多样性分数
        """
        if len(recommended) < 2:
            return 0.0
        
        similarities = []
        for i in range(len(recommended)):
            for j in range(i + 1, len(recommended)):
                item_i = recommended[i]
                item_j = recommended[j]
                
                if item_i in item_to_idx and item_j in item_to_idx:
                    idx_i = item_to_idx[item_i]
                    idx_j = item_to_idx[item_j]
                    sim = item_similarity_matrix[idx_i, idx_j]
                    similarities.append(sim)
        
        if not similarities:
            return 0.0
        
        avg_similarity = np.mean(similarities)
        return 1 - avg_similarity  # 多样性 = 1 - 平均相似度
    
    def evaluate_user(self, recommended: List[int], relevant: List[int],
                     k_values: List[int] = [5, 10, 20]) -> Dict[str, Any]:
        """
        评估单个用户的推荐结果
        
        Args:
            recommended: 推荐列表
            relevant: 相关商品列表
            k_values: 要评估的K值列表
            
        Returns:
            评估指标字典
        """
        metrics = {}
        
        for k in k_values:
            metrics[f'precision@{k}'] = self.precision_at_k(recommended, relevant, k)
            metrics[f'recall@{k}'] = self.recall_at_k(recommended, relevant, k)
            metrics[f'f1@{k}'] = self.f1_score_at_k(recommended, relevant, k)
            metrics[f'ndcg@{k}'] = self.ndcg_at_k(recommended, relevant, k)
            metrics[f'hit_rate@{k}'] = self.hit_rate_at_k(recommended, relevant, k)
        
        metrics['map'] = self.average_precision(recommended, relevant)
        metrics['mrr'] = self.mrr(recommended, relevant)
        
        return metrics
    
    def evaluate_model(self, recommendations: Dict[int, List[int]],
                      ground_truth: Dict[int, List[int]],
                      k_values: List[int] = [5, 10, 20]) -> Dict[str, float]:
        """
        评估整个模型
        
        Args:
            recommendations: {user_id: [recommended_items]}
            ground_truth: {user_id: [relevant_items]}
            k_values: 要评估的K值列表
            
        Returns:
            平均评估指标
        """
        logger.info(f"评估模型 (用户数: {len(recommendations)})")
        
        all_metrics = defaultdict(list)
        
        for user_id in recommendations:
            if user_id not in ground_truth:
                continue
            
            recommended = recommendations[user_id]
            relevant = ground_truth[user_id]
            
            user_metrics = self.evaluate_user(recommended, relevant, k_values)
            
            for metric, value in user_metrics.items():
                all_metrics[metric].append(value)
        
        # 计算平均值
        avg_metrics = {}
        for metric, values in all_metrics.items():
            avg_metrics[metric] = np.mean(values) if values else 0.0
        
        # 记录历史
        self.metrics_history.append(avg_metrics)
        
        # 打印结果
        logger.info("评估结果:")
        for k in k_values:
            logger.info(f"  K={k}:")
            logger.info(f"    Precision@{k}: {avg_metrics[f'precision@{k}']:.4f}")
            logger.info(f"    Recall@{k}: {avg_metrics[f'recall@{k}']:.4f}")
            logger.info(f"    F1@{k}: {avg_metrics[f'f1@{k}']:.4f}")
            logger.info(f"    NDCG@{k}: {avg_metrics[f'ndcg@{k}']:.4f}")
            logger.info(f"    Hit Rate@{k}: {avg_metrics[f'hit_rate@{k}']:.4f}")
        
        logger.info(f"  MAP: {avg_metrics['map']:.4f}")
        logger.info(f"  MRR: {avg_metrics['mrr']:.4f}")
        
        return avg_metrics
    
    def save_metrics(self, metrics: Dict[str, float], filepath: str = "logs/evaluation_metrics.txt"):
        """
        保存评估指标到文件
        
        Args:
            metrics: 评估指标
            filepath: 保存路径
        """
        import os
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write("推荐系统评估指标\n")
            f.write("=" * 60 + "\n\n")
            
            for metric, value in sorted(metrics.items()):
                f.write(f"{metric}: {value:.4f}\n")
        
        logger.info(f"评估指标已保存到 {filepath}")


if __name__ == "__main__":
    # 示例用法
    evaluator = RecommenderEvaluator()
    
    # 模拟数据
    recommended = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    relevant = [2, 5, 8, 15, 20]
    
    # 评估单个用户
    metrics = evaluator.evaluate_user(recommended, relevant, k_values=[5, 10])
    
    print("单用户评估:")
    for metric, value in metrics.items():
        print(f"  {metric}: {value:.4f}")
    
    # 模拟多用户评估
    recommendations = {
        1: [1, 2, 3, 4, 5],
        2: [10, 20, 30, 40, 50],
        3: [5, 15, 25, 35, 45]
    }
    
    ground_truth = {
        1: [2, 5, 8],
        2: [20, 30],
        3: [15, 25, 35]
    }
    
    avg_metrics = evaluator.evaluate_model(recommendations, ground_truth, k_values=[5])
    
    print("\n模型整体评估:")
    for metric, value in avg_metrics.items():
        print(f"  {metric}: {value:.4f}")
