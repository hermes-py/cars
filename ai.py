import random
import math
import json
import os
import numpy as np

HIDDEN_SIZE = 64      # default number of hidden-layer neurons (adjustable at runtime with the K / L keys)
MIN_HIDDEN = 8        # lower bound of the runtime-adjustable hidden layer size
MAX_HIDDEN = 256      # upper bound of the runtime-adjustable hidden layer size
HIDDEN_STEP = 8       # neurons added / removed per key press (x4 while Shift is held)


class NeuralNetwork:
    def __init__(self, input_size=10, hidden_size=HIDDEN_SIZE, output_size=2):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.w1 = np.random.uniform(-1, 1, (input_size, hidden_size))
        self.w2 = np.random.uniform(-1, 1, (hidden_size, output_size))
        self.speed_cap = 1.0     # evolving speed-limit gene: the throttle output can never exceed it (0.12..1.0)

    def forward(self, inputs):
        hidden = np.tanh(np.dot(inputs, self.w1))
        outputs = np.tanh(np.dot(hidden, self.w2))
        return outputs.tolist()

    def clone(self):
        """Deep copy (weights and speed-limit gene). Cars that share one brain object
        would all change together when one of them is mutated, hence the copy."""
        nn = NeuralNetwork(self.input_size, self.hidden_size, self.output_size)
        nn.w1 = self.w1.copy()
        nn.w2 = self.w2.copy()
        nn.speed_cap = getattr(self, "speed_cap", 1.0)
        return nn

    @staticmethod
    def crossover(parent1, parent2):
        child = NeuralNetwork(parent1.input_size, parent1.hidden_size, parent1.output_size)
        m1 = np.random.random(parent1.w1.shape) < 0.5
        m2 = np.random.random(parent1.w2.shape) < 0.5
        child.w1 = np.where(m1, parent1.w1, parent2.w1)
        child.w2 = np.where(m2, parent1.w2, parent2.w2)
        child.speed_cap = random.choice((getattr(parent1, "speed_cap", 1.0),
                                         getattr(parent2, "speed_cap", 1.0)))
        return child

    def mutate(self, rate=0.15, magnitude=0.35):
        for w in (self.w1, self.w2):
            mask = np.random.random(w.shape) < rate
            w += mask * np.random.normal(0, magnitude, w.shape)

    MIN_SPEED_CAP = 0.12

    def mutate_speed_cap(self, sigma):
        """Mutates the speed-limit gene on a logarithmic scale (multiplicative change).
        The limit stays within [MIN_SPEED_CAP, 1.0]; 1.0 = unlimited (the old behaviour)."""
        cap = getattr(self, "speed_cap", 1.0) * math.exp(random.gauss(0.0, sigma))
        self.speed_cap = max(self.MIN_SPEED_CAP, min(1.0, cap))

    def resized(self, new_input_size, new_hidden_size=None):
        """Keeps the learned weights when the input and/or hidden layer size changes.
        Input layout: [sensors..., speed, slip, angle_diff]. The last 3 inputs ALWAYS stay
        at the end; sensor rows are added / removed before them.
        If the hidden layer GROWS, the output weights of the new neurons start at 0: the
        network behaves exactly like before at first and evolution brings the new neurons
        into play later. If the hidden layer SHRINKS, the surplus neurons are dropped
        (behaviour may change)."""
        new_hidden_size = self.hidden_size if new_hidden_size is None else new_hidden_size
        if new_input_size == self.input_size and new_hidden_size == self.hidden_size:
            return self
        old_s = self.input_size - 3
        new_s = new_input_size - 3
        H0, H1 = self.hidden_size, new_hidden_size
        # 1) sensor rows (at the old hidden size)
        w1 = np.zeros((new_input_size, H0))
        for k in range(new_s):
            src = 0 if new_s <= 1 else int(round(k * (old_s - 1) / (new_s - 1)))
            src = max(0, min(old_s - 1, src))
            w1[k] = self.w1[src] * (old_s / max(1, new_s))
            if new_s > old_s:
                w1[k] += np.random.normal(0, 0.05, H0)
        w1[new_s:] = self.w1[old_s:]
        w2 = self.w2.copy()
        # 2) hidden layer size
        if H1 > H0:
            extra = H1 - H0
            w1 = np.concatenate([w1, np.random.normal(0, 0.3, (new_input_size, extra))], axis=1)
            w2 = np.concatenate([w2, np.zeros((extra, self.output_size))], axis=0)
        elif H1 < H0:
            w1 = w1[:, :H1]
            w2 = w2[:H1, :]
        nn = NeuralNetwork(new_input_size, H1, self.output_size)
        nn.w1 = w1
        nn.w2 = w2
        nn.speed_cap = getattr(self, "speed_cap", 1.0)
        return nn

    def save_to_file(self, filename="best_brain.json"):
        """Saves the brain as JSON. It is written to a temporary file first and then moved into
        place, so an error or shutdown mid-write cannot corrupt the previous save.
        Returns whether the save succeeded."""
        data = {
            "input_size": self.input_size,
            "hidden_size": self.hidden_size,
            "output_size": self.output_size,
            "w1": self.w1.tolist(),
            "w2": self.w2.tolist(),
            "speed_cap": float(getattr(self, "speed_cap", 1.0))
        }
        tmp = filename + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=4)
            os.replace(tmp, filename)
        except OSError as e:
            print(f"[ERROR] could not save '{filename}': {e}")
            return False
        print(f"[SAVED] Neural network saved to '{filename}'.")
        return True

    @classmethod
    def load_from_file(cls, filename="best_brain.json"):
        """Loads a saved brain. Returns None instead of crashing when the file is missing,
        corrupt or has inconsistent dimensions."""
        if not os.path.exists(filename):
            print(f"[ERROR] '{filename}' not found!")
            return None
        try:
            with open(filename, "r", encoding="utf-8") as f:
                data = json.load(f)
            i, h, o = int(data["input_size"]), int(data["hidden_size"]), int(data["output_size"])
            w1 = np.array(data["w1"], dtype=float)
            w2 = np.array(data["w2"], dtype=float)
            if o != 2 or w1.shape != (i, h) or w2.shape != (h, o) or i < 4:
                raise ValueError(f"inconsistent weight shapes: w1={w1.shape}, w2={w2.shape}")
            if not (np.isfinite(w1).all() and np.isfinite(w2).all()):
                raise ValueError("weights contain invalid (NaN / infinite) values")
            cap = float(data.get("speed_cap", 1.0))      # missing in old saves: unlimited
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
            print(f"[ERROR] could not read '{filename}': {e}")
            return None
        nn = cls(i, h, o)
        nn.w1 = w1
        nn.w2 = w2
        nn.speed_cap = max(cls.MIN_SPEED_CAP, min(1.0, cap))
        print(f"[LOADED] '{filename}' loaded successfully.")
        return nn
