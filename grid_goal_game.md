# Grid Goal RL Game Using Q-Learning

## 1. Problem Idea

This assignment builds a small game where an agent learns to:
- reach a goal cell,
- avoid penalty cells,
- and reduce unnecessary movement.

The learning method used is **Q-learning**, which helps the agent improve by trial and error.

## 2. Environment

The game uses a `4 x 4` grid:
- `S` is the starting position,
- `G` is the goal,
- `P` cells give negative rewards,
- normal cells are safe but still cost a small step penalty.

The agent starts at the top-left corner and must learn a route to the bottom-right goal.

## 3. Actions

At each state, the agent can choose one of four actions:
- `up`
- `down`
- `left`
- `right`

If the move would go outside the grid, the agent stays within the boundary.

## 4. Reward Design

The reward function is designed to shape useful behavior:
- every move has a small negative reward to encourage shorter paths,
- entering a penalty cell gives a stronger negative reward,
- reaching the goal gives a large positive reward.

This reward balance teaches the agent to prefer safe and efficient paths.

## 5. Learning Method

The agent uses **Q-learning**:

\[
Q(s, a) \leftarrow Q(s, a) + \alpha \left[r + \gamma \max Q(s', a') - Q(s, a)\right]
\]

Where:
- `alpha` is the learning rate,
- `gamma` is the discount factor,
- `epsilon` is used for exploration during training.

The agent begins by exploring and gradually becomes more greedy as training continues.

## 6. Output

The program prints:
- the grid environment,
- the learned policy,
- the path followed after training,
- and a training summary.

The learned policy is shown with arrows:
- `^` for up
- `v` for down
- `<` for left
- `>` for right

## 7. Implementation File

The main implementation is in:
- `grid_goal_q_learning.py`

Run it with:

```bash
python grid_goal_q_learning.py
```
