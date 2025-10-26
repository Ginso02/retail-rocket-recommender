"""
数据预处理模块
负责清洗和转换原始数据，为推荐算法准备数据
"""

import os
import pandas as pd
import numpy as np
from typing import Tuple, Dict, List
from sklearn.model_selection import train_test_split
from loguru import logger
import joblib


class DataPreprocessor:
    """数据预处理器"""
    
    def __init__(self, min_user_interactions: int = 3, min_item_interactions: int = 3):
        """
        初始化预处理器
        
        Args:
            min_user_interactions: 用户最少交互次数阈值
            min_item_interactions: 商品最少交互次数阈值
        """
        self.min_user_interactions = min_user_interactions
        self.min_item_interactions = min_item_interactions
        
    def create_interaction_matrix(self, events: pd.DataFrame) -> pd.DataFrame:
        """
        创建用户-物品交互矩阵
        
        Args:
            events: 事件数据
            
        Returns:
            交互数据，包含 user_id, item_id, rating, timestamp
        """
        logger.info("创建用户-物品交互矩阵...")
        
        # 定义事件权重
        event_weights = {
            'view': 1.0,
            'addtocart': 2.0,
            'transaction': 3.0
        }
        
        # 添加权重列
        events['weight'] = events['event'].map(event_weights).fillna(1.0)
        
        # 按用户和物品聚合交互
        interactions = events.groupby(['visitorid', 'itemid']).agg({
            'weight': 'sum',
            'timestamp': 'max'  # 使用最后一次交互时间
        }).reset_index()
        
        # 重命名列
        interactions.columns = ['user_id', 'item_id', 'rating', 'timestamp']
        
        # 归一化评分到 1-5 范围
        max_rating = interactions['rating'].max()
        interactions['rating'] = 1 + (interactions['rating'] / max_rating) * 4
        
        logger.info(f"创建了 {len(interactions):,} 条交互记录")
        
        return interactions
    
    def filter_sparse_data(self, interactions: pd.DataFrame) -> pd.DataFrame:
        """
        过滤稀疏数据（交互次数过少的用户和商品）
        
        Args:
            interactions: 交互数据
            
        Returns:
            过滤后的交互数据
        """
        logger.info("过滤稀疏数据...")
        
        original_count = len(interactions)
        
        # 迭代过滤，直到没有更多的用户或商品被移除
        while True:
            # 统计每个用户的交互次数
            user_counts = interactions['user_id'].value_counts()
            active_users = user_counts[user_counts >= self.min_user_interactions].index
            
            # 统计每个商品的交互次数
            item_counts = interactions['item_id'].value_counts()
            active_items = item_counts[item_counts >= self.min_item_interactions].index
            
            # 过滤
            filtered = interactions[
                interactions['user_id'].isin(active_users) &
                interactions['item_id'].isin(active_items)
            ]
            
            # 如果没有更多数据被过滤，退出循环
            if len(filtered) == len(interactions):
                break
                
            interactions = filtered
        
        removed_count = original_count - len(interactions)
        logger.info(f"移除了 {removed_count:,} 条稀疏交互 ({removed_count/original_count*100:.2f}%)")
        logger.info(f"剩余 {len(interactions):,} 条交互")
        
        return interactions
    
    def create_user_item_mappings(self, interactions: pd.DataFrame) -> Tuple[Dict, Dict, Dict, Dict]:
        """
        创建用户和物品ID映射（原始ID <-> 连续索引）
        
        Args:
            interactions: 交互数据
            
        Returns:
            (user_to_idx, idx_to_user, item_to_idx, idx_to_item)
        """
        unique_users = sorted(interactions['user_id'].unique())
        unique_items = sorted(interactions['item_id'].unique())
        
        user_to_idx = {user: idx for idx, user in enumerate(unique_users)}
        idx_to_user = {idx: user for user, idx in user_to_idx.items()}
        
        item_to_idx = {item: idx for idx, item in enumerate(unique_items)}
        idx_to_item = {idx: item for item, idx in item_to_idx.items()}
        
        logger.info(f"创建映射: {len(user_to_idx)} 用户, {len(item_to_idx)} 商品")
        
        return user_to_idx, idx_to_user, item_to_idx, idx_to_item
    
    def split_train_test(self, interactions: pd.DataFrame, test_size: float = 0.2, 
                         random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        划分训练集和测试集（按时间划分）
        
        Args:
            interactions: 交互数据
            test_size: 测试集比例
            random_state: 随机种子
            
        Returns:
            (train_data, test_data)
        """
        logger.info(f"划分训练集和测试集 (测试集比例: {test_size})...")
        
        # 按时间排序
        interactions = interactions.sort_values('timestamp')
        
        # 为每个用户保留一部分最新的交互作为测试集
        train_list = []
        test_list = []
        
        for user_id in interactions['user_id'].unique():
            user_data = interactions[interactions['user_id'] == user_id]
            n = len(user_data)
            n_test = max(1, int(n * test_size))
            
            train_list.append(user_data.iloc[:-n_test])
            test_list.append(user_data.iloc[-n_test:])
        
        train_data = pd.concat(train_list, ignore_index=True)
        test_data = pd.concat(test_list, ignore_index=True)
        
        logger.info(f"训练集: {len(train_data):,} 条交互")
        logger.info(f"测试集: {len(test_data):,} 条交互")
        
        return train_data, test_data
    
    def process_item_properties(self, item_properties: pd.DataFrame) -> pd.DataFrame:
        """
        处理商品属性数据
        
        Args:
            item_properties: 原始商品属性数据
            
        Returns:
            处理后的商品特征矩阵
        """
        logger.info("处理商品属性数据...")
        
        # 透视表：每个商品的属性作为列
        item_features = item_properties.pivot_table(
            index='itemid',
            columns='property',
            values='value',
            aggfunc='first'
        ).reset_index()
        
        logger.info(f"处理了 {len(item_features):,} 个商品的属性")
        
        return item_features
    
    def save_processed_data(self, data: Dict, output_dir: str = "data/processed"):
        """
        保存处理后的数据
        
        Args:
            data: 包含所有处理后数据的字典
            output_dir: 输出目录
        """
        os.makedirs(output_dir, exist_ok=True)
        
        logger.info(f"保存处理后的数据到 {output_dir}...")
        
        # 保存DataFrames
        for name, df in data.items():
            if isinstance(df, pd.DataFrame):
                filepath = os.path.join(output_dir, f"{name}.csv")
                df.to_csv(filepath, index=False)
                logger.info(f"保存 {name}: {filepath}")
            else:
                # 保存其他对象（如映射字典）
                filepath = os.path.join(output_dir, f"{name}.pkl")
                joblib.dump(df, filepath)
                logger.info(f"保存 {name}: {filepath}")
    
    def load_processed_data(self, output_dir: str = "data/processed") -> Dict:
        """
        加载处理后的数据
        
        Args:
            output_dir: 数据目录
            
        Returns:
            包含所有数据的字典
        """
        logger.info(f"从 {output_dir} 加载处理后的数据...")
        
        data = {}
        
        # 加载CSV文件
        csv_files = ['train_data', 'test_data', 'item_features']
        for name in csv_files:
            filepath = os.path.join(output_dir, f"{name}.csv")
            if os.path.exists(filepath):
                data[name] = pd.read_csv(filepath)
                logger.info(f"加载 {name}: {len(data[name])} 行")
        
        # 加载PKL文件
        pkl_files = ['user_to_idx', 'idx_to_user', 'item_to_idx', 'idx_to_item']
        for name in pkl_files:
            filepath = os.path.join(output_dir, f"{name}.pkl")
            if os.path.exists(filepath):
                data[name] = joblib.load(filepath)
                logger.info(f"加载 {name}: {len(data[name])} 项")
        
        return data


def preprocess_pipeline(events: pd.DataFrame, item_properties: pd.DataFrame,
                       min_user_interactions: int = 3, min_item_interactions: int = 3,
                       test_size: float = 0.2, random_state: int = 42) -> Dict:
    """
    完整的数据预处理流程
    
    Args:
        events: 事件数据
        item_properties: 商品属性数据
        min_user_interactions: 用户最少交互次数
        min_item_interactions: 商品最少交互次数
        test_size: 测试集比例
        random_state: 随机种子
        
    Returns:
        包含所有处理后数据的字典
    """
    preprocessor = DataPreprocessor(min_user_interactions, min_item_interactions)
    
    # 1. 创建交互矩阵
    interactions = preprocessor.create_interaction_matrix(events)
    
    # 2. 过滤稀疏数据
    interactions = preprocessor.filter_sparse_data(interactions)
    
    # 3. 创建ID映射
    user_to_idx, idx_to_user, item_to_idx, idx_to_item = preprocessor.create_user_item_mappings(interactions)
    
    # 4. 划分训练集和测试集
    train_data, test_data = preprocessor.split_train_test(interactions, test_size, random_state)
    
    # 5. 处理商品属性
    item_features = preprocessor.process_item_properties(item_properties)
    
    # 返回所有数据
    return {
        'train_data': train_data,
        'test_data': test_data,
        'item_features': item_features,
        'user_to_idx': user_to_idx,
        'idx_to_user': idx_to_user,
        'item_to_idx': item_to_idx,
        'idx_to_item': idx_to_item,
        'interactions': interactions
    }


if __name__ == "__main__":
    from data_loader import DataLoader
    
    # 加载数据
    loader = DataLoader()
    events, item_props, _ = loader.load_all()
    
    # 预处理
    processed_data = preprocess_pipeline(events, item_props)
    
    # 保存
    preprocessor = DataPreprocessor()
    preprocessor.save_processed_data(processed_data)
    
    print("\n预处理完成!")
    print(f"训练集大小: {len(processed_data['train_data'])}")
    print(f"测试集大小: {len(processed_data['test_data'])}")
    print(f"用户数: {len(processed_data['user_to_idx'])}")
    print(f"商品数: {len(processed_data['item_to_idx'])}")
