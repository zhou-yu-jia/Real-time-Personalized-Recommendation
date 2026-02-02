import torch
import numpy as np
from sklearn.metrics import precision_score, ndcg_score
from src.models.dynamic_interest_encoder import DynamicInterestEncoder
from src.models.actor_critic import Actor, Critic
from src.models.adaptive_learning import OnlineAdaptiveLearner
from src.data.simulate_data import prepare_dataset
from src.data.data_loader import load_alibaba_dataset, load_amazon_dataset

class DIA_DRRM_Trainer:
    def __init__(self, config, dataset_name=None):
        self.config = config
        if dataset_name:
            # 加载真实数据集
            if dataset_name == 'alibaba':
                self.dataset = load_alibaba_dataset('datasets/Alibaba/user_action.csv')
            elif dataset_name == 'amazon':
                self.dataset = load_amazon_dataset('datasets/Amazon/amazon.csv')
            else:
                raise ValueError('Unknown dataset name')
            
            # 生成嵌入向量
            self.dataset['user_embeddings'] = torch.randn(self.dataset['num_users'], config['embedding_dim'])
            self.dataset['item_embeddings'] = torch.randn(self.dataset['num_items'], config['embedding_dim'])
            self.dataset['embedding_dim'] = config['embedding_dim']
            self.dataset['max_seq_length'] = max(len(seq) for seq in self.dataset['user_sequences'].values()) if self.dataset['user_sequences'] else 0
        else:
            # 使用模拟数据集
            self.dataset = prepare_dataset(
                num_users=config['num_users'],
                num_items=config['num_items'],
                embedding_dim=config['embedding_dim'],
                max_seq_length=config['max_seq_length']
            )
        
        # 初始化模型组件
        self.dynamic_interest_encoder = DynamicInterestEncoder(
            user_embedding_dim=config['embedding_dim'],
            item_embedding_dim=config['embedding_dim'],
            hidden_dim=config['hidden_dim']
        )
        
        self.actor = Actor(
            user_embedding_dim=config['embedding_dim'],
            item_embedding_dim=config['embedding_dim'],
            hidden_dim=config['hidden_dim'],
            num_items=self.dataset['num_items'],
            max_recommendation_length=config['max_recommendation_length']
        )
        
        self.critic = Critic(
            user_embedding_dim=config['embedding_dim'],
            item_embedding_dim=config['embedding_dim'],
            hidden_dim=config['hidden_dim']
        )
        
        self.learner = OnlineAdaptiveLearner(
            actor=self.actor,
            critic=self.critic,
            learning_rate=config['learning_rate']
        )
    
    def train(self, epochs=100, batch_size=32):
        """
        训练模型
        """
        for epoch in range(epochs):
            total_reward = 0
            total_steps = 0
            
            # 遍历用户
            for user_id, user_sequence in self.dataset['user_sequences'].items():
                if len(user_sequence) < 2:
                    continue
                
                # 准备输入数据
                item_sequence = []
                for item_id in user_sequence:
                    item_sequence.append(self.dataset['item_embeddings'][item_id].unsqueeze(0))
                
                if len(item_sequence) == 0:
                    continue
                
                item_sequence = torch.cat(item_sequence).unsqueeze(0)
                
                # 计算用户动态兴趣
                user_dynamic_interest = self.dynamic_interest_encoder(item_sequence)
                
                # 生成推荐
                action_distribution = self.actor(user_dynamic_interest)
                action = action_distribution.sample()
                
                # 计算奖励（简化版）
                reward = np.random.rand() * 2 - 1  # 随机奖励
                total_reward += reward
                total_steps += 1
                
                # 存储转换
                self.learner.store_transition(
                    user_dynamic_interest,
                    action.item(),
                    reward,
                    user_dynamic_interest,  # 简化处理
                    False  # 简化处理
                )
            
            # 执行学习
            if total_steps > 0:
                critic_loss, actor_loss = self.learner.learn()
                avg_reward = total_reward / total_steps
                
                print(f"Epoch {epoch+1}/{epochs}, "
                      f"Avg Reward: {avg_reward:.4f}, "
                      f"Critic Loss: {critic_loss:.4f}, "
                      f"Actor Loss: {actor_loss:.4f}")
    
    def evaluate(self, top_k=10):
        """
        评估模型性能
        """
        precision_list = []
        ndcg_list = []
        
        # 遍历用户
        for user_id, user_sequence in self.dataset['user_sequences'].items():
            if len(user_sequence) < 2:
                continue
            
            # 准备输入数据
            item_sequence = []
            for item_id in user_sequence[:-1]:  # 最后一个作为目标
                item_sequence.append(self.dataset['item_embeddings'][item_id].unsqueeze(0))
            
            if len(item_sequence) == 0:
                continue
            
            item_sequence = torch.cat(item_sequence).unsqueeze(0)
            target_item = user_sequence[-1]
            
            # 计算用户动态兴趣
            user_dynamic_interest = self.dynamic_interest_encoder(item_sequence)
            
            # 生成推荐
            action_distribution = self.actor(user_dynamic_interest)
            logits = action_distribution.logits.squeeze(0)
            top_items = torch.topk(logits, top_k).indices.tolist()
            
            # 计算评估指标
            # 精确率
            precision = 1.0 if target_item in top_items else 0.0
            precision_list.append(precision)
            
            # NDCG
            if target_item in top_items:
                rank = top_items.index(target_item) + 1
                ndcg = 1.0 / np.log2(rank + 1)
            else:
                ndcg = 0.0
            ndcg_list.append(ndcg)
        
        # 计算平均指标
        avg_precision = np.mean(precision_list)
        avg_ndcg = np.mean(ndcg_list)
        
        print(f"Evaluation Results:")
        print(f"Precision@{top_k}: {avg_precision:.4f}")
        print(f"NDCG@{top_k}: {avg_ndcg:.4f}")
        
        return {
            'precision': avg_precision,
            'ndcg': avg_ndcg
        }
    
    def save_model(self, path):
        """
        保存模型
        """
        torch.save({
            'dynamic_interest_encoder': self.dynamic_interest_encoder.state_dict(),
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict(),
            'config': self.config
        }, path)
    
    def load_model(self, path):
        """
        加载模型
        """
        checkpoint = torch.load(path)
        self.dynamic_interest_encoder.load_state_dict(checkpoint['dynamic_interest_encoder'])
        self.actor.load_state_dict(checkpoint['actor'])
        self.critic.load_state_dict(checkpoint['critic'])
        self.config = checkpoint['config']

if __name__ == "__main__":
    # 配置参数
    config = {
        'num_users': 1000,
        'num_items': 100,
        'embedding_dim': 64,
        'hidden_dim': 128,
        'max_seq_length': 20,
        'max_recommendation_length': 10,
        'learning_rate': 1e-3,
        'batch_size': 32
    }
    
    # 初始化训练器
    trainer = DIA_DRRM_Trainer(config)
    
    # 训练模型
    trainer.train(epochs=50)
    
    # 评估模型
    trainer.evaluate(top_k=10)
    
    # 保存模型
    trainer.save_model('models/dia_drrm_model.pth')