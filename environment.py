# environment.py
import random


class sort_dqn:
    """
    強化学習用のソート環境
    ------------------------------------------
    状態: [i, j, 比較結果]
        i, j : 比較対象インデックス
        比較結果 : 1 (入れ替えが必要) / 0 (不要)
    行動:
        0 : 現在の i, j をスワップ
        1~N : 新しいペア (i, j) を選択
    報酬:
        正しいスワップなら +2, 間違いなら -3, それ以外 -1
    終了条件:
        リストが完全に昇順にソートされたとき
    ------------------------------------------
    """

    def __init__(self, action_meaning: dict, list_size: int):
        self.action_meaning = action_meaning  # アクションID → ペア (i, j)
        self.list_size = list_size
        self.list = list(range(self.list_size - 1, -1, -1))  # 初期リスト（降順）
        self.agent_state = [-1, -1, -1]  # 初期状態 [i, j, 比較結果]

    # ======================================================
    # 状態遷移
    # ======================================================
    def next_state(self, state: list, action: int) -> list:
        """
        現在の状態と行動から次の状態を生成する
        """
        next_state = state.copy()

        # 現在の比較ペア
        i, j = next_state[0], next_state[1]

        # 行動0：スワップを実行
        if action == 0:
            if (i != -1) and (j != -1):
                self.list[i], self.list[j] = self.list[j], self.list[i]

        # 行動1以降：比較ペアの選択
        else:
            i, j = self.action_meaning[action]
            next_state[0], next_state[1] = i, j

        # 比較結果の更新
        if i < j:
            next_state[-1] = int(self.list[i] > self.list[j])
        else:
            next_state[-1] = int(self.list[i] < self.list[j])

        return next_state

    # ======================================================
    # 報酬設計
    # ======================================================
    def reward(self, state: list, action: int, next_state: list):
        """
        報酬の生成
        """
        r = -1
        done = False
        if action == 0:  # スワップを実行した場合のみ評価
            r = 2 if state[-1] == 1 else -3

        # ソート完了判定
        if self.list == sorted(self.list):
            done = True

        return r, done

    # ======================================================
    # 環境のリセット
    # ======================================================
    def reset(self):
        """
        リストと状態を初期化
        """
        my_list = self.list.copy()
        random.shuffle(my_list)
        while my_list == sorted(my_list):
            random.shuffle(my_list)
        self.list = my_list
        self.agent_state = [-1, -1, -1]
        return self.agent_state

    # ======================================================
    # 1ステップ実行
    # ======================================================
    def step(self, action: int):
        """
        行動を1ステップ実行して次の状態・報酬・終了フラグを返す
        """
        state = self.agent_state.copy()
        next_state = self.next_state(state, action)
        reward, done = self.reward(state, action, next_state)
        self.agent_state = next_state
        return next_state, reward, done
