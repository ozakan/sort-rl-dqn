# main.py
import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import pandas as pd
from collections import deque

from environment import sort_dqn
import NN
import settings


# ======================================================
#  乱数シード固定
# ======================================================
def fix_seeds(seed=0):
    """再現性を保つためのシード固定"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


# ======================================================
#  Replay Buffer
# ======================================================
class ReplayBuffer:
    def __init__(self, buffer_size, batch_size):
        self.buffer = deque(maxlen=buffer_size)
        self.batch_size = batch_size

    def add(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def __len__(self):
        return len(self.buffer)

    def sample(self):
        batch = random.sample(self.buffer, self.batch_size)
        state, action, reward, next_state, done = zip(*batch)
        return (
            torch.tensor(state, dtype=torch.float32, device=settings.device),
            torch.tensor(action, dtype=torch.long, device=settings.device),
            torch.tensor(reward, dtype=torch.float32, device=settings.device),
            torch.tensor(next_state, dtype=torch.float32, device=settings.device),
            torch.tensor(done, dtype=torch.float32, device=settings.device),
        )


# ======================================================
#  DQNエージェント
# ======================================================
class DQNAgent:
    def __init__(self, action_size, state_size):
        fix_seeds(settings.seed)
        self.gamma = settings.gamma
        self.lr = settings.lr
        self.epsilon = settings.epsilon_start
        self.buffer_size = settings.buffer_size
        self.batch_size = settings.batch_size
        self.action_size = action_size
        self.state_size = state_size

        self.replay_buffer = ReplayBuffer(self.buffer_size, self.batch_size)
        self.qnet = NN.QNet(action_size, state_size).to(settings.device)
        self.qnet_target = NN.QNet(action_size, state_size).to(settings.device)
        self.optimizer = optim.Adam(self.qnet.parameters(), lr=self.lr)
        self.loss_fn = nn.MSELoss()

    def get_action(self, state):
        """ε-greedy 方策"""
        if np.random.rand() < self.epsilon:
            return np.random.choice(self.action_size), 'random'
        state = torch.tensor([state], dtype=torch.float32, device=settings.device)
        self.qnet.eval()
        with torch.no_grad():
            qs = self.qnet(state)
        return qs.argmax().item(), 'greedy'

    def update(self, state, action, reward, next_state, done):
        """DQNの1ステップ更新"""
        self.replay_buffer.add(state, action, reward, next_state, done)
        if len(self.replay_buffer) < self.batch_size:
            return None

        state, action, reward, next_state, done = self.replay_buffer.sample()
        q_values = self.qnet(state)
        q = q_values[np.arange(len(action)), action]

        with torch.no_grad():
            next_q = self.qnet_target(next_state).max(1)[0]
            target = reward + (1 - done) * self.gamma * next_q

        loss = self.loss_fn(q, target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()

    def sync_qnet(self):
        """ターゲットネットの同期"""
        self.qnet_target.load_state_dict(self.qnet.state_dict())


# ======================================================
#  メイン学習ループ
# ======================================================
def train_sort_dqn():
    fix_seeds(settings.seed)

    for size in settings.list_sizes:
        # アクションの定義を先に作成してから渡す
        action_meaning = {0: 'swap'}
        a = 1
        for i in range(size):
            for j in range(size):
                if i < j:
                    action_meaning[a] = [i, j]
                    a += 1

        env = sort_dqn(action_meaning, size)
        state_size = settings.state_size
        action_size = len(action_meaning)
        agent = DQNAgent(action_size, state_size)

        results = []
        success = 0

        for episode in range(settings.episodes + 1):
            # εの減衰
            agent.epsilon = max(
                settings.epsilon_min,
                agent.epsilon - settings.epsilon_decay
            )

            state = env.reset()
            done = False
            total_reward = 0
            loop = 0
            greedy_swap = 0
            swap_count = 0

            while not done:
                loop += 1
                action, mode = agent.get_action(state)
                next_state, reward, done = env.step(action)
                agent.update(state, action, reward, next_state, done)
                state = next_state
                total_reward += reward

                if mode == 'greedy' and action == 0 and state[-1]:
                    greedy_swap += 1
                if done or loop > settings.max_step:
                    if done:
                        success += 1
                    break

            swap_rate = greedy_swap / swap_count if swap_count else 0
            results.append([episode, total_reward, loop, swap_rate])

            # ターゲットネット同期
            if episode % settings.sync_interval == 0:
                agent.sync_qnet()

            # ログ出力
            #if episode % 100 == 0 or episode > settings.episodes - 10:
            print(f"[EP{episode}] success={success} epsilon={agent.epsilon:.3f}")

        # ===== 結果の保存 =====
        save_dir = os.path.join(settings.save_path, f"{size}/")
        os.makedirs(save_dir, exist_ok=True)

        # DataFrame化
        df = pd.DataFrame(results, columns=["episode", "reward", "loops", "swap"])

        # 学習曲線
        plt.figure()
        plt.plot(df["episode"], df["reward"])
        plt.title("Reward Curve")
        plt.xlabel("Episode")
        plt.ylabel("Reward")
        plt.grid(True)
        plt.savefig(os.path.join(save_dir, "reward.png"), dpi=300)
        plt.close()

        plt.figure()
        plt.plot(df["episode"], df["loops"])
        plt.title("Loop Count")
        plt.xlabel("Episode")
        plt.ylabel("Steps")
        plt.grid(True)
        plt.savefig(os.path.join(save_dir, "loops.png"), dpi=300)
        plt.close()

        plt.figure()
        plt.plot(df["episode"], df["swap"])
        plt.title("Swap Rate")
        plt.xlabel("Episode")
        plt.ylabel("Rate")
        plt.grid(True)
        plt.savefig(os.path.join(save_dir, "swap.png"), dpi=300)
        plt.close()

        # モデル保存
        torch.save(agent.qnet.state_dict(), os.path.join(save_dir, "model.pt"))
        print(f"List size {size} の学習完了")


if __name__ == "__main__":
    train_sort_dqn()
