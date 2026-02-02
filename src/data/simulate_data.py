import numpy as np
import pandas as pd
import torch

def generate_user_item_interactions(num_users=1000, num_items=100, max_seq_length=20, num_interactions=50000):
    """
    生成用户-物品交互数据
    """
    users = np.random.randint(0, num_users, size=num_interactions)
    items = np.random.randint(0, num_items, size=num_interactions)
    timestamps = np.sort(np.random.randint(0, 100000, size=num_interactions))
    
    # 生成用户行为序列
    user_sequences = {}
    for user in range(num_users):
        user_items = items[users == user]
        if len(user_items) > max_seq_length:
            user_items = user_items[-max_seq_length:]
        user_sequences[user] = user_items
    
    # 创建DataFrame
    interactions_df = pd.DataFrame({
        'user_id': users,
        'item_id': items,
        'timestamp': timestamps,
        'rating': np.random.randint(1, 6, size=num_interactions)
    })
    
    return interactions_df, user_sequences

def generate_embeddings(num_users, num_items, embedding_dim=64):
    """
    生成用户和物品的嵌入
    """
    user_embeddings = torch.randn(num_users, embedding_dim)
    item_embeddings = torch.randn(num_items, embedding_dim)
    return user_embeddings, item_embeddings

def prepare_dataset(num_users=1000, num_items=100, embedding_dim=64, max_seq_length=20):
    """
    准备完整的数据集
    """
    interactions_df, user_sequences = generate_user_item_interactions(
        num_users=num_users,
        num_items=num_items,
        max_seq_length=max_seq_length
    )
    
    user_embeddings, item_embeddings = generate_embeddings(
        num_users=num_users,
        num_items=num_items,
        embedding_dim=embedding_dim
    )
    
    return {
        'interactions': interactions_df,
        'user_sequences': user_sequences,
        'user_embeddings': user_embeddings,
        'item_embeddings': item_embeddings,
        'num_users': num_users,
        'num_items': num_items,
        'embedding_dim': embedding_dim,
        'max_seq_length': max_seq_length
    }

if __name__ == "__main__":
    dataset = prepare_dataset()
    print(f"生成的数据集包含 {dataset['num_users']} 个用户和 {dataset['num_items']} 个物品")
    print(f"用户-物品交互数据形状: {dataset['interactions'].shape}")
    print(f"用户嵌入形状: {dataset['user_embeddings'].shape}")
    print(f"物品嵌入形状: {dataset['item_embeddings'].shape}")