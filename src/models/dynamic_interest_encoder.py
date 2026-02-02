import torch
import torch.nn as nn

class DynamicInterestEncoder(nn.Module):
    def __init__(self, user_embedding_dim, item_embedding_dim, hidden_dim, num_layers=1):
        super(DynamicInterestEncoder, self).__init__()
        self.gru = nn.GRU(
            input_size=item_embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True
        )
        self.fc = nn.Linear(hidden_dim, user_embedding_dim)
        self.relu = nn.ReLU()
    
    def forward(self, item_sequence):
        """
        输入：item_sequence - 物品序列，形状为(batch_size, seq_len, item_embedding_dim)
        输出：user_dynamic_interest - 用户动态兴趣表示，形状为(batch_size, user_embedding_dim)
        """
        # GRU处理序列
        _, hidden = self.gru(item_sequence)
        # 取最后一层的隐藏状态
        hidden = hidden[-1]
        # 映射到用户嵌入维度
        user_dynamic_interest = self.relu(self.fc(hidden))
        return user_dynamic_interest