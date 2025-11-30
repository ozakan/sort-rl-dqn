# NN.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import settings


class QNet(nn.Module):
    """
    Deep Q-Network (DQN)
    入力: 状態ベクトル (state)
    出力: 各アクションに対するQ値
    """

    def __init__(self, action_size: int, state_size: int):
        super().__init__()
        # --- ネットワーク構造 ---
        self.fc1 = nn.Linear(state_size, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, action_size)

        # --- 重み初期化（Kaiming）---
        nn.init.kaiming_normal_(self.fc1.weight)
        nn.init.kaiming_normal_(self.fc2.weight)
        nn.init.kaiming_normal_(self.fc3.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """順伝播"""
        x = x.to(settings.device)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x
