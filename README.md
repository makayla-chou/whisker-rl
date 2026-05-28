# WhiskerRL: Reinforcement Learning Cat Simulator

WhiskerRL is an interactive reinforcement learning dashboard that trains and compares three virtual cat agents using Q-learning. Each cat learns how to choose actions based on its current needs, including hunger, energy, and happiness. The goal is to show how different reward systems and environment conditions affect learned behavior over time.

The project uses a simple virtual pet simulation as a way to demonstrate reinforcement learning concepts such as states, actions, rewards, exploration, policy learning, and baseline evaluation.

## Project Overview

In this simulation, each cat is modeled as an agent. At each step, the cat observes its current state and chooses one of four possible actions:

- Eat
- Sleep
- Play
- Scratch

After taking an action, the cat receives a reward or penalty based on whether the action improved its condition. Over many training episodes, the cat updates a Q-table that stores the expected value of each action in each state. This allows the cat to gradually learn which actions lead to better outcomes.

The dashboard visualizes how each cat learns over time and compares the trained Q-learning agents against a random baseline.

## Cat Agents

The project includes three cat agents, each trained under a different condition:

### Elie: Balanced Agent

Elie is trained in a balanced environment where eating, sleeping, and playing are rewarded when they match the cat’s needs. Scratching is penalized, but not as heavily as in the strict condition.

This agent represents a standard reinforcement learning environment with relatively balanced rewards and penalties.

### Winky: Strict Owner Agent

Winky is trained under a stricter reward system. Destructive behavior, such as scratching, receives a much larger penalty. The cat is also more strongly penalized when hunger, energy, or happiness fall into poor states.

This agent shows how changing the reward function can shape behavior and discourage certain actions more aggressively.

### Celia: Chaotic Environment Agent

Celia is trained in a chaotic environment where the cat’s needs can change unpredictably after each action. Hunger may increase, energy may drop, or happiness may decrease at random.

This agent demonstrates how environmental instability can make learning harder, even when the underlying Q-learning algorithm stays the same.

## State Space

Each cat’s state is represented by three values:

```python
(hunger, energy, happiness)
