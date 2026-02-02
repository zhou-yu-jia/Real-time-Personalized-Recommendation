import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

class UserCF:
    """
    用户协同过滤基线模型
    """
    def __init__(self, dataset):
        self.dataset = dataset
        self.user_similarity = None
        self._compute_user_similarity()
    
    def _compute_user_similarity(self):
        """
        计算用户相似度
        """
        num_users = self.dataset['num_users']
        user_embeddings = self.dataset['user_embeddings'].numpy()
        self.user_similarity = cosine_similarity(user_embeddings)
    
    def recommend(self, user_id, top_k=10):
        """
        为用户推荐物品
        """
        # 计算用户相似度
        similar_users = np.argsort(-self.user_similarity[user_id])[1:11]  # 前10个最相似的用户
        
        # 收集相似用户喜欢的物品
        recommended_items = set()
        for similar_user in similar_users:
            if similar_user in self.dataset['user_sequences']:
                user_items = self.dataset['user_sequences'][similar_user]
                recommended_items.update(user_items)
        
        # 排除用户已经交互过的物品
        if user_id in self.dataset['user_sequences']:
            user_items = set(self.dataset['user_sequences'][user_id])
            recommended_items = recommended_items - user_items
        
        return list(recommended_items)[:top_k]

class MatrixFactorization:
    """
    矩阵分解基线模型
    """
    def __init__(self, dataset):
        self.dataset = dataset
    
    def recommend(self, user_id, top_k=10):
        """
        为用户推荐物品
        """
        user_embedding = self.dataset['user_embeddings'][user_id].numpy()
        item_embeddings = self.dataset['item_embeddings'].numpy()
        
        # 计算用户对所有物品的评分预测
        scores = np.dot(item_embeddings, user_embedding)
        
        # 排序并选择top-k
        top_items = np.argsort(-scores)
        
        # 排除用户已经交互过的物品
        if user_id in self.dataset['user_sequences']:
            user_items = set(self.dataset['user_sequences'][user_id])
            top_items = [item for item in top_items if item not in user_items]
        
        return top_items[:top_k]

class ContentBasedFiltering:
    """
    基于内容的过滤基线模型
    """
    def __init__(self, dataset):
        self.dataset = dataset
    
    def recommend(self, user_id, top_k=10):
        """
        为用户推荐物品
        """
        if user_id not in self.dataset['user_sequences']:
            return []
        
        # 获取用户交互过的物品
        user_items = self.dataset['user_sequences'][user_id]
        if len(user_items) == 0:
            return []
        
        # 计算用户偏好
        user_preference = np.mean([self.dataset['item_embeddings'][item].numpy() for item in user_items], axis=0)
        
        # 计算所有物品与用户偏好的相似度
        item_embeddings = self.dataset['item_embeddings'].numpy()
        similarities = cosine_similarity(item_embeddings, user_preference.reshape(1, -1)).flatten()
        
        # 排序并选择top-k
        top_items = np.argsort(-similarities)
        
        # 排除用户已经交互过的物品
        top_items = [item for item in top_items if item not in user_items]
        
        return top_items[:top_k]

def evaluate_model(model, dataset, top_k=10):
    """
    评估模型性能
    """
    precision_list = []
    ndcg_list = []
    
    # 遍历用户
    for user_id, user_sequence in dataset['user_sequences'].items():
        if len(user_sequence) < 2:
            continue
        
        # 真实物品（最后一个）
        true_item = user_sequence[-1]
        
        # 获取推荐列表
        recommended_items = model.recommend(user_id, top_k=top_k)
        
        if len(recommended_items) == 0:
            continue
        
        # 计算精确率
        precision = 1.0 if true_item in recommended_items else 0.0
        precision_list.append(precision)
        
        # 计算NDCG
        if true_item in recommended_items:
            rank = recommended_items.index(true_item) + 1
            ndcg = 1.0 / np.log2(rank + 1)
        else:
            ndcg = 0.0
        ndcg_list.append(ndcg)
    
    # 计算平均指标
    avg_precision = np.mean(precision_list) if precision_list else 0.0
    avg_ndcg = np.mean(ndcg_list) if ndcg_list else 0.0
    
    return {
        'precision': avg_precision,
        'ndcg': avg_ndcg
    }

def run_baseline_comparison(dataset):
    """
    运行基线模型比较
    """
    # 初始化基线模型
    user_cf = UserCF(dataset)
    mf = MatrixFactorization(dataset)
    cbf = ContentBasedFiltering(dataset)
    
    # 评估模型
    user_cf_results = evaluate_model(user_cf, dataset)
    mf_results = evaluate_model(mf, dataset)
    cbf_results = evaluate_model(cbf, dataset)
    
    # 打印结果
    print("Baseline Model Results:")
    print(f"User-CF: Precision={user_cf_results['precision']:.4f}, NDCG={user_cf_results['ndcg']:.4f}")
    print(f"MF: Precision={mf_results['precision']:.4f}, NDCG={mf_results['ndcg']:.4f}")
    print(f"CBF: Precision={cbf_results['precision']:.4f}, NDCG={cbf_results['ndcg']:.4f}")
    
    return {
        'User-CF': user_cf_results,
        'MF': mf_results,
        'CBF': cbf_results
    }