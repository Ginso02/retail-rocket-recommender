"""
数据分析模块
负责分析用户行为、商品统计等
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
from loguru import logger
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter


class DataAnalyzer:
    """数据分析器"""
    
    def __init__(self):
        """初始化分析器"""
        self.stats = {}
        
    def analyze_user_behavior(self, events: pd.DataFrame) -> Dict:
        """
        分析用户行为模式
        
        Args:
            events: 事件数据
            
        Returns:
            用户行为统计信息
        """
        logger.info("分析用户行为...")
        
        stats = {}
        
        # 基础统计
        stats['total_users'] = events['visitorid'].nunique()
        stats['total_events'] = len(events)
        stats['avg_events_per_user'] = events.groupby('visitorid').size().mean()
        
        # 事件类型分布
        stats['event_distribution'] = events['event'].value_counts().to_dict()
        stats['event_percentage'] = (events['event'].value_counts() / len(events) * 100).to_dict()
        
        # 用户活跃度分析
        user_activity = events.groupby('visitorid').size()
        stats['user_activity'] = {
            'min': user_activity.min(),
            'max': user_activity.max(),
            'median': user_activity.median(),
            'mean': user_activity.mean(),
            'std': user_activity.std()
        }
        
        # 按活跃度分组用户
        stats['user_segments'] = {
            'low_activity': (user_activity <= 5).sum(),
            'medium_activity': ((user_activity > 5) & (user_activity <= 20)).sum(),
            'high_activity': (user_activity > 20).sum()
        }
        
        # 时间分析
        events['hour'] = events['timestamp'].dt.hour
        events['day_of_week'] = events['timestamp'].dt.dayofweek
        
        stats['hourly_distribution'] = events['hour'].value_counts().sort_index().to_dict()
        stats['daily_distribution'] = events['day_of_week'].value_counts().sort_index().to_dict()
        
        logger.info(f"总用户数: {stats['total_users']:,}")
        logger.info(f"总事件数: {stats['total_events']:,}")
        logger.info(f"平均每用户事件数: {stats['avg_events_per_user']:.2f}")
        
        return stats
    
    def analyze_items(self, events: pd.DataFrame, item_properties: pd.DataFrame = None) -> Dict:
        """
        分析商品统计
        
        Args:
            events: 事件数据
            item_properties: 商品属性数据（可选）
            
        Returns:
            商品统计信息
        """
        logger.info("分析商品统计...")
        
        stats = {}
        
        # 基础统计
        stats['total_items'] = events['itemid'].nunique()
        stats['avg_interactions_per_item'] = events.groupby('itemid').size().mean()
        
        # 商品交互次数分布
        item_popularity = events.groupby('itemid').size()
        stats['item_popularity'] = {
            'min': item_popularity.min(),
            'max': item_popularity.max(),
            'median': item_popularity.median(),
            'mean': item_popularity.mean(),
            'std': item_popularity.std()
        }
        
        # 热门商品
        top_items = events['itemid'].value_counts().head(20)
        stats['top_20_items'] = top_items.to_dict()
        
        # 冷门商品（长尾分析）
        stats['long_tail'] = {
            'items_with_1_interaction': (item_popularity == 1).sum(),
            'items_with_2_5_interactions': ((item_popularity >= 2) & (item_popularity <= 5)).sum(),
            'items_with_6_plus_interactions': (item_popularity > 5).sum()
        }
        
        # 按事件类型统计
        for event_type in events['event'].unique():
            event_items = events[events['event'] == event_type]
            stats[f'{event_type}_items'] = event_items['itemid'].nunique()
        
        logger.info(f"总商品数: {stats['total_items']:,}")
        logger.info(f"平均每商品交互数: {stats['avg_interactions_per_item']:.2f}")
        
        return stats
    
    def analyze_conversion_funnel(self, events: pd.DataFrame) -> Dict:
        """
        分析转化漏斗（浏览 -> 加购 -> 购买）
        
        Args:
            events: 事件数据
            
        Returns:
            转化漏斗统计
        """
        logger.info("分析转化漏斗...")
        
        stats = {}
        
        # 按事件类型统计用户
        view_users = set(events[events['event'] == 'view']['visitorid'])
        addtocart_users = set(events[events['event'] == 'addtocart']['visitorid'])
        transaction_users = set(events[events['event'] == 'transaction']['visitorid'])
        
        stats['total_viewers'] = len(view_users)
        stats['total_cart_users'] = len(addtocart_users)
        stats['total_buyers'] = len(transaction_users)
        
        # 转化率
        if stats['total_viewers'] > 0:
            stats['view_to_cart_rate'] = len(addtocart_users) / len(view_users) * 100
            stats['view_to_buy_rate'] = len(transaction_users) / len(view_users) * 100
        
        if stats['total_cart_users'] > 0:
            stats['cart_to_buy_rate'] = len(transaction_users) / len(addtocart_users) * 100
        
        # 商品级别的转化
        item_views = events[events['event'] == 'view']['itemid'].value_counts()
        item_purchases = events[events['event'] == 'transaction']['itemid'].value_counts()
        
        stats['items_viewed'] = len(item_views)
        stats['items_purchased'] = len(item_purchases)
        stats['item_conversion_rate'] = len(item_purchases) / len(item_views) * 100
        
        logger.info(f"浏览用户: {stats['total_viewers']:,}")
        logger.info(f"加购用户: {stats['total_cart_users']:,} ({stats.get('view_to_cart_rate', 0):.2f}%)")
        logger.info(f"购买用户: {stats['total_buyers']:,} ({stats.get('view_to_buy_rate', 0):.2f}%)")
        
        return stats
    
    def analyze_user_item_matrix_sparsity(self, interactions: pd.DataFrame) -> Dict:
        """
        分析用户-物品矩阵的稀疏性
        
        Args:
            interactions: 交互数据
            
        Returns:
            稀疏性统计
        """
        logger.info("分析矩阵稀疏性...")
        
        n_users = interactions['user_id'].nunique()
        n_items = interactions['item_id'].nunique()
        n_interactions = len(interactions)
        
        total_possible = n_users * n_items
        sparsity = 1 - (n_interactions / total_possible)
        
        stats = {
            'n_users': n_users,
            'n_items': n_items,
            'n_interactions': n_interactions,
            'total_possible_interactions': total_possible,
            'sparsity': sparsity * 100,
            'density': (1 - sparsity) * 100
        }
        
        logger.info(f"用户数: {n_users:,}, 商品数: {n_items:,}")
        logger.info(f"实际交互: {n_interactions:,} / {total_possible:,}")
        logger.info(f"稀疏度: {sparsity*100:.4f}%")
        
        return stats
    
    def generate_report(self, events: pd.DataFrame, interactions: pd.DataFrame = None,
                       item_properties: pd.DataFrame = None) -> str:
        """
        生成完整的数据分析报告
        
        Args:
            events: 事件数据
            interactions: 交互数据（可选）
            item_properties: 商品属性数据（可选）
            
        Returns:
            报告文本
        """
        logger.info("生成数据分析报告...")
        
        report_lines = []
        report_lines.append("=" * 80)
        report_lines.append("数据分析报告")
        report_lines.append("=" * 80)
        report_lines.append("")
        
        # 用户行为分析
        user_stats = self.analyze_user_behavior(events)
        report_lines.append("【用户行为分析】")
        report_lines.append(f"总用户数: {user_stats['total_users']:,}")
        report_lines.append(f"总事件数: {user_stats['total_events']:,}")
        report_lines.append(f"平均每用户事件数: {user_stats['avg_events_per_user']:.2f}")
        report_lines.append("")
        report_lines.append("事件类型分布:")
        for event, count in user_stats['event_distribution'].items():
            pct = user_stats['event_percentage'][event]
            report_lines.append(f"  {event}: {count:,} ({pct:.2f}%)")
        report_lines.append("")
        report_lines.append("用户活跃度分段:")
        for segment, count in user_stats['user_segments'].items():
            report_lines.append(f"  {segment}: {count:,}")
        report_lines.append("")
        
        # 商品分析
        item_stats = self.analyze_items(events, item_properties)
        report_lines.append("【商品统计】")
        report_lines.append(f"总商品数: {item_stats['total_items']:,}")
        report_lines.append(f"平均每商品交互数: {item_stats['avg_interactions_per_item']:.2f}")
        report_lines.append("")
        report_lines.append("商品长尾分布:")
        for category, count in item_stats['long_tail'].items():
            report_lines.append(f"  {category}: {count:,}")
        report_lines.append("")
        
        # 转化漏斗
        funnel_stats = self.analyze_conversion_funnel(events)
        report_lines.append("【转化漏斗】")
        report_lines.append(f"浏览用户: {funnel_stats['total_viewers']:,}")
        report_lines.append(f"加购用户: {funnel_stats['total_cart_users']:,} ({funnel_stats.get('view_to_cart_rate', 0):.2f}%)")
        report_lines.append(f"购买用户: {funnel_stats['total_buyers']:,} ({funnel_stats.get('view_to_buy_rate', 0):.2f}%)")
        report_lines.append(f"商品转化率: {funnel_stats['item_conversion_rate']:.2f}%")
        report_lines.append("")
        
        # 矩阵稀疏性
        if interactions is not None:
            sparsity_stats = self.analyze_user_item_matrix_sparsity(interactions)
            report_lines.append("【矩阵稀疏性】")
            report_lines.append(f"用户数: {sparsity_stats['n_users']:,}")
            report_lines.append(f"商品数: {sparsity_stats['n_items']:,}")
            report_lines.append(f"交互数: {sparsity_stats['n_interactions']:,}")
            report_lines.append(f"稀疏度: {sparsity_stats['sparsity']:.4f}%")
            report_lines.append("")
        
        report_lines.append("=" * 80)
        
        report = "\n".join(report_lines)
        
        # 保存报告
        with open("logs/data_analysis_report.txt", "w", encoding="utf-8") as f:
            f.write(report)
        
        logger.info("报告已保存到 logs/data_analysis_report.txt")
        
        return report


if __name__ == "__main__":
    from data_loader import DataLoader
    from data_preprocessor import preprocess_pipeline
    
    # 加载数据
    loader = DataLoader()
    events, item_props, _ = loader.load_all()
    
    # 预处理
    processed_data = preprocess_pipeline(events, item_props)
    
    # 分析
    analyzer = DataAnalyzer()
    report = analyzer.generate_report(events, processed_data['interactions'], item_props)
    
    print(report)
