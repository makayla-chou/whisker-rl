import random
import pandas as pd
from cat_env import CatEnvironment

CAT_CONFIGS = {
    "Elie": {
        "cat_type": "balanced",
        "description": "Balanced reward system"
    },
    "Winky": {
        "cat_type": "strict",
        "description": "Strict owner reward system"
    },
    "Celia": {
        "cat_type": "chaotic",
        "description": "Chaotic environment"
    },

    "WinkyFat": {
        "cat_type": "fat",
        "description": "Fatty"
    }
}


def train_cat(
    cat_name="Elie",
    episodes=1000,
    steps_per_episode=25,
    alpha=0.1,
    gamma=0.9,
    epsilon=0.2
):
    cat_type = CAT_CONFIGS[cat_name]["cat_type"]

    env = CatEnvironment(cat_type=cat_type)
    actions = env.actions

    q_table = {}
    training_history = []

    for episode in range(episodes):
        state = env.reset()
        total_reward = 0
        action_counts = {action: 0 for action in actions}

        for step in range(steps_per_episode):
            if state not in q_table:
                q_table[state] = {action: 0 for action in actions}

            if random.random() < epsilon:
                action = random.choice(actions)
            else:
                action = max(q_table[state], key=q_table[state].get)

            next_state, reward = env.step(action)

            if next_state not in q_table:
                q_table[next_state] = {action: 0 for action in actions}

            old_value = q_table[state][action]
            next_best = max(q_table[next_state].values())

            new_value = old_value + alpha * (reward + gamma * next_best - old_value)
            q_table[state][action] = new_value

            state = next_state
            total_reward += reward
            action_counts[action] += 1

        training_history.append({
            "cat": cat_name,
            "episode": episode,
            "total_reward": total_reward,
            "eat": action_counts["eat"],
            "sleep": action_counts["sleep"],
            "play": action_counts["play"],
            "scratch": action_counts["scratch"]
        })

    history_df = pd.DataFrame(training_history)
    history_df["moving_avg_reward"] = history_df["total_reward"].rolling(window=50).mean()

    return q_table, history_df


def evaluate_cat(cat_name, q_table, episodes=100, steps_per_episode=25):
    cat_type = CAT_CONFIGS[cat_name]["cat_type"]

    env = CatEnvironment(cat_type=cat_type)
    actions = env.actions

    results = []

    for episode in range(episodes):
        state = env.reset()
        total_reward = 0
        action_counts = {action: 0 for action in actions}

        for step in range(steps_per_episode):
            if state in q_table:
                action = max(q_table[state], key=q_table[state].get)
            else:
                action = random.choice(actions)

            next_state, reward = env.step(action)

            total_reward += reward
            action_counts[action] += 1
            state = next_state

        results.append({
            "cat": cat_name,
            "episode": episode,
            "total_reward": total_reward,
            "eat": action_counts["eat"],
            "sleep": action_counts["sleep"],
            "play": action_counts["play"],
            "scratch": action_counts["scratch"]
        })

    return pd.DataFrame(results)


def run_random_baseline(cat_name, episodes=100, steps_per_episode=25):
    cat_type = CAT_CONFIGS[cat_name]["cat_type"]

    env = CatEnvironment(cat_type=cat_type)
    actions = env.actions

    results = []

    for episode in range(episodes):
        state = env.reset()
        total_reward = 0
        action_counts = {action: 0 for action in actions}

        for step in range(steps_per_episode):
            action = random.choice(actions)
            next_state, reward = env.step(action)

            total_reward += reward
            action_counts[action] += 1
            state = next_state

        results.append({
            "cat": cat_name,
            "episode": episode,
            "total_reward": total_reward,
            "eat": action_counts["eat"],
            "sleep": action_counts["sleep"],
            "play": action_counts["play"],
            "scratch": action_counts["scratch"]
        })

    return pd.DataFrame(results)


def train_all_cats(
    episodes=1000,
    steps_per_episode=25,
    alpha=0.1,
    gamma=0.9,
    epsilon=0.2
):
    q_tables = {}
    all_history = []

    for cat_name in CAT_CONFIGS:
        q_table, history_df = train_cat(
            cat_name=cat_name,
            episodes=episodes,
            steps_per_episode=steps_per_episode,
            alpha=alpha,
            gamma=gamma,
            epsilon=epsilon
        )

        q_tables[cat_name] = q_table
        all_history.append(history_df)

    combined_history_df = pd.concat(all_history, ignore_index=True)

    return q_tables, combined_history_df