import torch
import torch.optim as optim
import numpy as np

class OnlineAdaptiveLearner:
    def __init__(self, actor, critic, learning_rate=1e-3, batch_size=32, memory_capacity=10000):
        self.actor = actor
        self.critic = critic
        self.actor_optimizer = optim.Adam(actor.parameters(), lr=learning_rate)
        self.critic_optimizer = optim.Adam(critic.parameters(), lr=learning_rate)
        self.batch_size = batch_size
        self.memory_capacity = memory_capacity
        self.memory = []
        self.gamma = 0.99  # 折扣因子
        self.epsilon = 0.1  # 探索率
    
    def store_transition(self, state, action, reward, next_state, done):
        """
        存储转换到经验回放缓冲区
        """
        transition = (state, action, reward, next_state, done)
        if len(self.memory) >= self.memory_capacity:
            self.memory.pop(0)
        self.memory.append(transition)
    
    def sample_batch(self):
        """
        从经验回放缓冲区采样批次
        """
        batch_indices = np.random.choice(len(self.memory), min(self.batch_size, len(self.memory)), replace=False)
        batch = [self.memory[i] for i in batch_indices]
        return batch
    
    def update_learning_rate(self, performance_metric):
        """
        根据性能指标自适应调整学习率
        """
        # 简单的学习率调整策略：性能下降时减小学习率
        for param_group in self.actor_optimizer.param_groups:
            if performance_metric < 0.7:
                param_group['lr'] *= 0.9
            elif performance_metric > 0.9:
                param_group['lr'] *= 1.1
        
        for param_group in self.critic_optimizer.param_groups:
            if performance_metric < 0.7:
                param_group['lr'] *= 0.9
            elif performance_metric > 0.9:
                param_group['lr'] *= 1.1
    
    def learn(self):
        """
        执行一次学习迭代
        """
        if len(self.memory) < self.batch_size:
            return
        
        batch = self.sample_batch()
        states, actions, rewards, next_states, dones = zip(*batch)
        
        # 转换为张量
        states = torch.cat(states)
        actions = torch.tensor(actions, dtype=torch.long)
        rewards = torch.tensor(rewards, dtype=torch.float32).unsqueeze(1)
        next_states = torch.cat(next_states)
        dones = torch.tensor(dones, dtype=torch.float32).unsqueeze(1)
        
        # 更新Critic
        with torch.no_grad():
            next_values = self.critic(next_states, next_states)  # 简化处理
            target_values = rewards + (1 - dones) * self.gamma * next_values
        
        current_values = self.critic(states, states)  # 简化处理
        critic_loss = torch.nn.functional.mse_loss(current_values, target_values)
        
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()
        
        # 更新Actor
        action_distributions = self.actor(states)
        log_probs = action_distributions.log_prob(actions)
        advantages = target_values - current_values
        actor_loss = -(log_probs * advantages.detach()).mean()
        
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()
        
        return critic_loss.item(), actor_loss.item()