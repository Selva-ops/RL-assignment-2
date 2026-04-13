from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Position:
    row: int
    col: int


class GridGoalGame:
    def __init__(self) -> None:
        self.rows = 4
        self.cols = 4
        self.start = Position(0, 0)
        self.goal = Position(3, 3)
        self.penalties = {
            Position(1, 1): -8.0,
            Position(1, 3): -6.0,
            Position(2, 2): -10.0,
        }
        self.actions = ["up", "down", "left", "right"]
        self.step_cost = -1.0
        self.goal_reward = 20.0
        self.gamma = 0.9

    def reset(self) -> Position:
        return self.start

    def is_terminal(self, state: Position) -> bool:
        return state == self.goal

    def move(self, state: Position, action: str) -> Position:
        row, col = state.row, state.col

        if action == "up":
            row = max(0, row - 1)
        elif action == "down":
            row = min(self.rows - 1, row + 1)
        elif action == "left":
            col = max(0, col - 1)
        elif action == "right":
            col = min(self.cols - 1, col + 1)

        return Position(row, col)

    def step(self, state: Position, action: str) -> tuple[Position, float, bool]:
        next_state = self.move(state, action)
        reward = self.step_cost

        if next_state in self.penalties:
            reward += self.penalties[next_state]

        if next_state == self.goal:
            reward += self.goal_reward

        done = self.is_terminal(next_state)
        return next_state, reward, done

    def all_states(self) -> list[Position]:
        return [Position(row, col) for row in range(self.rows) for col in range(self.cols)]

    def render(self, path: list[Position] | None = None) -> str:
        path_positions = set(path or [])
        lines: list[str] = []

        for row in range(self.rows):
            cells: list[str] = []
            for col in range(self.cols):
                state = Position(row, col)
                if state == self.start:
                    symbol = "S"
                elif state == self.goal:
                    symbol = "G"
                elif state in self.penalties:
                    symbol = "P"
                else:
                    symbol = "."

                if state in path_positions and state not in {self.start, self.goal}:
                    symbol = "*"

                cells.append(symbol)
            lines.append(" ".join(cells))

        return "\n".join(lines)


def epsilon_greedy_action(
    q_table: dict[Position, dict[str, float]],
    state: Position,
    actions: list[str],
    epsilon: float,
) -> str:
    if random.random() < epsilon:
        return random.choice(actions)

    return max(q_table[state], key=q_table[state].get)


def train_agent(
    game: GridGoalGame,
    episodes: int = 1200,
    alpha: float = 0.1,
    epsilon: float = 0.2,
    epsilon_decay: float = 0.995,
    min_epsilon: float = 0.02,
) -> tuple[dict[Position, dict[str, float]], list[float]]:
    q_table = {
        state: {action: 0.0 for action in game.actions}
        for state in game.all_states()
    }
    episode_rewards: list[float] = []

    for _ in range(episodes):
        state = game.reset()
        total_reward = 0.0

        for _ in range(50):
            action = epsilon_greedy_action(q_table, state, game.actions, epsilon)
            next_state, reward, done = game.step(state, action)

            best_next_q = max(q_table[next_state].values())
            current_q = q_table[state][action]
            updated_q = current_q + alpha * (
                reward + game.gamma * best_next_q - current_q
            )
            q_table[state][action] = updated_q

            total_reward += reward
            state = next_state

            if done:
                break

        epsilon = max(min_epsilon, epsilon * epsilon_decay)
        episode_rewards.append(total_reward)

    return q_table, episode_rewards


def extract_policy(
    game: GridGoalGame,
    q_table: dict[Position, dict[str, float]],
) -> dict[Position, str]:
    policy: dict[Position, str] = {}

    for state in game.all_states():
        if game.is_terminal(state):
            policy[state] = "goal"
        else:
            policy[state] = max(q_table[state], key=q_table[state].get)

    return policy


def action_symbol(action: str) -> str:
    return {
        "up": "^",
        "down": "v",
        "left": "<",
        "right": ">",
        "goal": "G",
    }[action]


def render_policy(game: GridGoalGame, policy: dict[Position, str]) -> str:
    lines: list[str] = []

    for row in range(game.rows):
        cells: list[str] = []
        for col in range(game.cols):
            state = Position(row, col)
            if state == game.start:
                cells.append("S")
            elif state in game.penalties:
                cells.append("P")
            else:
                cells.append(action_symbol(policy[state]))
        lines.append(" ".join(cells))

    return "\n".join(lines)


def run_greedy_episode(
    game: GridGoalGame,
    policy: dict[Position, str],
    max_steps: int = 20,
) -> tuple[list[Position], float]:
    state = game.reset()
    path = [state]
    total_reward = 0.0

    for _ in range(max_steps):
        action = policy[state]
        if action == "goal":
            break

        next_state, reward, done = game.step(state, action)
        path.append(next_state)
        total_reward += reward
        state = next_state

        if done:
            break

    return path, total_reward


def average_last_rewards(rewards: list[float], window: int = 100) -> float:
    sample = rewards[-window:] if len(rewards) >= window else rewards
    return sum(sample) / len(sample)


def main() -> None:
    random.seed(7)
    game = GridGoalGame()
    q_table, rewards = train_agent(game)
    policy = extract_policy(game, q_table)
    path, total_reward = run_greedy_episode(game, policy)

    print("Grid Goal Q-Learning Game")
    print("-" * 30)
    print("Legend: S = start, G = goal, P = penalty, * = learned path")
    print("\nEnvironment")
    print(game.render())

    print("\nLearned Policy")
    print(render_policy(game, policy))

    print("\nGreedy Path After Training")
    print(game.render(path))

    print("\nPath Taken")
    print(" -> ".join(f"({state.row},{state.col})" for state in path))

    print("\nTraining Summary")
    print(f"Episodes trained       : {len(rewards)}")
    print(f"Average reward last 100: {average_last_rewards(rewards):.2f}")
    print(f"Greedy episode reward  : {total_reward:.2f}")


if __name__ == "__main__":
    main()
