"""
数据加载模块
负责从原始数据文件中加载Retail Rocket数据集
"""

import os
import pandas as pd
from typing import Tuple, Optional
from loguru import logger


class DataLoader:
    """数据加载器"""
    
    def __init__(self, data_dir: str = "data/raw"):
        """
        初始化数据加载器
        
        Args:
            data_dir: 原始数据目录
        """
        self.data_dir = data_dir
        self.events_file = os.path.join(data_dir, "events.csv")
        self.items_file = os.path.join(data_dir, "item_properties.csv")
        self.category_file = os.path.join(data_dir, "category_tree.csv")
        
    def load_events(self) -> pd.DataFrame:
        """
        加载用户行为事件数据
        
        Returns:
            events DataFrame with columns: timestamp, visitorid, event, itemid, transactionid
        """
        logger.info(f"加载事件数据: {self.events_file}")
        
        if not os.path.exists(self.events_file):
            raise FileNotFoundError(
                f"事件数据文件不存在: {self.events_file}\n"
                "请从 https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset 下载数据集"
            )
        
        df = pd.read_csv(self.events_file)
        logger.info(f"成功加载 {len(df):,} 条事件记录")
        
        # 转换时间戳
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        
        return df
    
    def load_item_properties(self) -> pd.DataFrame:
        """
        加载商品属性数据
        
        Returns:
            item_properties DataFrame with columns: timestamp, itemid, property, value
        """
        logger.info(f"加载商品属性数据: {self.items_file}")
        
        # 检查是否有分片文件
        part1_file = self.items_file.replace('.csv', '_part1.csv')
        part2_file = self.items_file.replace('.csv', '_part2.csv')
        
        if os.path.exists(part1_file) and os.path.exists(part2_file):
            logger.info(f"检测到分片文件,合并 part1 和 part2")
            df1 = pd.read_csv(part1_file)
            df2 = pd.read_csv(part2_file)
            df = pd.concat([df1, df2], ignore_index=True)
            logger.info(f"成功合并 {len(df):,} 条商品属性记录")
        elif os.path.exists(self.items_file):
            df = pd.read_csv(self.items_file)
            logger.info(f"成功加载 {len(df):,} 条商品属性记录")
        else:
            raise FileNotFoundError(
                f"商品属性文件不存在: {self.items_file}\n"
                "请从 https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset 下载数据集"
            )
        
        # 转换时间戳
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        
        return df
    
    def load_category_tree(self) -> Optional[pd.DataFrame]:
        """
        加载商品类别树数据
        
        Returns:
            category_tree DataFrame with columns: categoryid, parentid
            如果文件不存在则返回 None
        """
        logger.info(f"加载类别树数据: {self.category_file}")
        
        if not os.path.exists(self.category_file):
            logger.warning(f"类别树文件不存在: {self.category_file}")
            return None
        
        df = pd.read_csv(self.category_file)
        logger.info(f"成功加载 {len(df):,} 条类别树记录")
        
        return df
    
    def load_all(self) -> Tuple[pd.DataFrame, pd.DataFrame, Optional[pd.DataFrame]]:
        """
        加载所有数据
        
        Returns:
            (events, item_properties, category_tree)
        """
        events = self.load_events()
        item_properties = self.load_item_properties()
        category_tree = self.load_category_tree()
        
        return events, item_properties, category_tree


def get_data_info(events: pd.DataFrame, item_properties: pd.DataFrame) -> dict:
    """
    获取数据集基本信息
    
    Args:
        events: 事件数据
        item_properties: 商品属性数据
    
    Returns:
        包含数据集统计信息的字典
    """
    info = {
        'total_events': len(events),
        'total_users': events['visitorid'].nunique(),
        'total_items': events['itemid'].nunique(),
        'event_types': events['event'].value_counts().to_dict(),
        'date_range': (events['timestamp'].min(), events['timestamp'].max()),
        'total_item_properties': len(item_properties),
        'property_types': item_properties['property'].value_counts().to_dict(),
    }
    
    return info


if __name__ == "__main__":
    # 测试数据加载
    loader = DataLoader()
    
    try:
        events, item_props, categories = loader.load_all()
        info = get_data_info(events, item_props)
        
        print("\n数据集信息:")
        print(f"总事件数: {info['total_events']:,}")
        print(f"总用户数: {info['total_users']:,}")
        print(f"总商品数: {info['total_items']:,}")
        print(f"事件类型分布: {info['event_types']}")
        print(f"数据时间范围: {info['date_range'][0]} 至 {info['date_range'][1]}")
        
    except FileNotFoundError as e:
        print(f"错误: {e}")
