import random

class CatEnvironment:
    def __init__(self, cat_type="balanced"):
        self.cat_type = cat_type
        self.actions = ["eat", "sleep", "play", "scratch"]
        self.reset()

    def reset(self):
        self.hunger = random.randint(0, 2)
        self.energy = random.randint(0, 2)
        self.happiness = random.randint(0, 2)
        return self.get_state()

    def get_state(self):
        return (self.hunger, self.energy, self.happiness)

    def apply_chaos(self):
        """
        Celia's environment randomly changes the cat's needs.
        This makes learning harder because the world is less predictable.
        """
        if self.cat_type == "chaotic":
            if random.random() < 0.35:
                self.hunger = min(2, self.hunger + 1)

            if random.random() < 0.25:
                self.energy = max(0, self.energy - 1)

            if random.random() < 0.25:
                self.happiness = max(0, self.happiness - 1)

    def step(self, action):
        reward = 0

        if action == "eat":
            if self.hunger == 2:
                reward += 15 if self.cat_type == "fat" else 10
            elif self.hunger == 1:
                reward += 8 if self.cat_type == "fat" else 4
            else:
                reward -= 1 if self.cat_type == "fat" else 2

            self.hunger = max(0, self.hunger - 1)
            self.energy = min(2, self.energy + 1)

        elif action == "sleep":
            if self.energy == 0:
                reward += 10
            elif self.energy == 1:
                reward += 4
            else:
                reward -= 2

            self.energy = min(2, self.energy + 1)
            self.hunger = min(2, self.hunger + 1)

        elif action == "play":
            if self.happiness == 0:
                reward += 10
            elif self.happiness == 1:
                reward += 4
            else:
                reward -= 1

            self.happiness = min(2, self.happiness + 1)
            self.energy = max(0, self.energy - 1)
            self.hunger = min(2, self.hunger + 1)

        elif action == "scratch":
            if self.cat_type == "strict":
                reward -= 18
            else:
                reward -= 8

            self.happiness = min(2, self.happiness + 1)

        # Winky gets stricter penalties for letting needs get bad
        if self.cat_type == "strict":
            if self.hunger == 2:
                reward -= 5
            if self.energy == 0:
                reward -= 5
            if self.happiness == 0:
                reward -= 5
        else:
            if self.hunger == 2:
                reward -= 3
            if self.energy == 0:
                reward -= 3
            if self.happiness == 0:
                reward -= 3

        # Celia's world changes unpredictably after each action
        self.apply_chaos()

        return self.get_state(), reward