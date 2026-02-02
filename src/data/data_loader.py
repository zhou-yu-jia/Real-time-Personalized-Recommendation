import pandas as pd
import numpy as np
import torch
from collections import defaultdict

def load_alibaba_dataset(path):
    """
    加载Alibaba数据集
    """
    df = pd.read_csv(path)
    
    # 处理时间戳
    df['timestamp'] = pd.to_datetime(df['time'])
    df = df.sort_values('timestamp')
    
    # 构建用户序列
    user_sequences = defaultdict(list)
    for _, row in df.iterrows():
        user_sequences[row['user_id']].append(row['item_id'])
    
    # 获取唯一用户和物品
    users = df['user_id'].unique()
    items = df['item_id'].unique()
    
    # 创建用户和物品的映射
    user_map = {user: i for i, user in enumerate(users)}
    item_map = {item: i for i, item in enumerate(items)}
    
    # 转换用户序列
    mapped_user_sequences = {}
    for user_id, item_ids in user_sequences.items():
        mapped_items = [item_map[item_id] for item_id in item_ids if item_id in item_map]
        if mapped_items:
            mapped_user_sequences[user_map[user_id]] = mapped_items
    
    return {
        'interactions': df,
        'user_sequences': mapped_user_sequences,
        'user_map': user_map,
        'item_map': item_map,
        'num_users': len(users),
        'num_items': len(items)
    }

def load_amazon_dataset(path):
    """
    加载Amazon数据集
    """
    df = pd.read_csv(path, header=None, names=['user_id', 'timestamp', 'item_id', 'category_id', 'subcategory_id'])
    
    # 构建用户序列
    user_sequences = defaultdict(list)
    for _, row in df.iterrows():
        user_sequences[row['user_id']].append(row['item_id'])
    
    # 获取唯一用户和物品
    users = df['user_id'].unique()
    items = df['item_id'].unique()
    
    # 创建用户和物品的映射
    user_map = {user: i for i, user in enumerate(users)}
    item_map = {item: i for i, item in enumerate(items)}
    
    # 转换用户序列
    mapped_user_sequences = {}
    for user_id, item_ids in user_sequences.items():
        mapped_items = [item_map[item_id] for item_id in item_ids if item_id in item_map]
        if mapped_items:
            mapped_user_sequences[user_map[user_id]] = mapped_items
    
    return {
        'interactions': df,
        'user_sequences': mapped_user_sequences,
        'user_map': user_map,
        'item_map': item_map,
        'num_users': len(users),
        'num_items': len(items)
    }

def generate_embeddings(num_users, num_items, embedding_dim=64):
    """
    生成用户和物品的嵌入
    """
    user_embeddings = torch.randn(num_users, embedding_dim)
    item_embeddings = torch.randn(num_items, embedding_dim)
    return user_embeddings, item_embeddings

def prepare_real_dataset(dataset_name, embedding_dim=64):
    """
    准备真实数据集
    """
    if dataset_name == 'alibaba':
        dataset = load_alibaba_dataset('datasets/Alibaba/user_action.csv')
    elif dataset_name == 'amazon':
        dataset = load_amazon_dataset('datasets/Amazon/amazon.csv')
    else:
        raise ValueError('Unknown dataset name')
    
    # 生成嵌入
    user_embeddings, item_embeddings = generate_embeddings(
        num_users=dataset['num_users'],
        num_items=dataset['num_items'],
        embedding_dim=embedding_dim
    )
    
    # 添加嵌入到数据集
    dataset['user_embeddings'] = user_embeddings
    dataset['item_embeddings'] = item_embeddings
    dataset['embedding_dim'] = embedding_dim
    dataset['max_seq_length'] = max(len(seq) for seq in dataset['user_sequences'].values()) if dataset['user_sequences'] else 0
    
    return dataset