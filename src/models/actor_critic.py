import torch
import torch.nn as nn
import torch.distributions as distributions

class Actor(nn.Module):
    def __init__(self, user_embedding_dim, item_embedding_dim, hidden_dim, num_items, max_recommendation_length):
        super(Actor, self).__init__()
        self.max_recommendation_length = max_recommendation_length
        self.fc1 = nn.Linear(user_embedding_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, num_items)
        self.relu = nn.ReLU()
    
    def forward(self, user_dynamic_interest):
        """
        输入：user_dynamic_interest - 用户动态兴趣表示
        输出：action_distribution - 推荐物品的概率分布
        """
        x = self.relu(self.fc1(user_dynamic_interest))
        logits = self.fc2(x)
        action_distribution = distributions.Categorical(logits=logits)
        return action_distribution

class Critic(nn.Module):
    def __init__(self, user_embedding_dim, item_embedding_dim, hidden_dim):
        super(Critic, self).__init__()
        self.fc1 = nn.Linear(user_embedding_dim + item_embedding_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1)
        self.relu = nn.ReLU()
    
    def forward(self, user_dynamic_interest, item_embedding):
        """
        输入：user_dynamic_interest - 用户动态兴趣表示
              item_embedding - 物品嵌入
        输出：value - 状态-动作价值估计
        """
        x = torch.cat([user_dynamic_interest, item_embedding], dim=1)
        x = self.relu(self.fc1(x))
        value = self.fc2(x)
        return value

class SequentialDecisionGenerator(nn.Module):
    def __init__(self, user_embedding_dim, item_embedding_dim, hidden_dim, num_items, max_recommendation_length):
        super(SequentialDecisionGenerator, self).__init__()
        self.actor = Actor(user_embedding_dim, item_embedding_dim, hidden_dim, num_items, max_recommendation_length)
        self.critic = Critic(user_embedding_dim, item_embedding_dim, hidden_dim)
        self.max_recommendation_length = max_recommendation_length
    
    def forward(self, user_dynamic_interest, item_embeddings):
        """
        输入：user_dynamic_interest - 用户动态兴趣表示
              item_embeddings - 所有物品的嵌入矩阵
        输出：recommendation_list - 推荐列表
              action_probs - 动作概率
              values - 价值估计
        """
        recommendation_list = []
        action_probs = []
        values = []
        
        for _ in range(self.max_recommendation_length):
            # 生成动作分布
            action_dist = self.actor(user_dynamic_interest)
            # 采样动作
            action = action_dist.sample()
            # 计算动作概率
            action_prob = action_dist.log_prob(action).unsqueeze(1)
            # 获取选中物品的嵌入
            selected_item_embedding = item_embeddings[action]
            # 计算价值估计
            value = self.critic(user_dynamic_interest, selected_item_embedding)
            
            recommendation_list.append(action)
            action_probs.append(action_prob)
            values.append(value)
        
        recommendation_list = torch.stack(recommendation_list, dim=1)
        action_probs = torch.cat(action_probs, dim=1)
        values = torch.cat(values, dim=1)
        
        return recommendation_list, action_probs, values