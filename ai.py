import random
import math
import json
import os
import numpy as np

HIDDEN_SIZE = 64      # gizli katman noron sayisi (eskiden 14). Denemek icin buradan degistir.


class NeuralNetwork:
    def __init__(self, input_size=10, hidden_size=HIDDEN_SIZE, output_size=2):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.w1 = np.random.uniform(-1, 1, (input_size, hidden_size))
        self.w2 = np.random.uniform(-1, 1, (hidden_size, output_size))
        self.speed_cap = 1.0     # evrimlesen hiz siniri geni: gaz cikti bunu asamaz (0.12..1.0)

    def forward(self, inputs):
        hidden = np.tanh(np.dot(inputs, self.w1))
        outputs = np.tanh(np.dot(hidden, self.w2))
        return outputs.tolist()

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
        """Hiz siniri genini logaritmik olcekte mutasyona ugratir (carpimsal degisim).
        Sinir [MIN_SPEED_CAP, 1.0] araligindadir; 1.0 = sinirsiz (eski davranis)."""
        cap = getattr(self, "speed_cap", 1.0) * math.exp(random.gauss(0.0, sigma))
        self.speed_cap = max(self.MIN_SPEED_CAP, min(1.0, cap))

    def resized(self, new_input_size, new_hidden_size=None):
        """Girdi ve/veya gizli katman boyutu degisince ogrenilmis agirliklari korur.
        Girdi duzeni: [sensorler..., hiz, kayma, aci_farki]. Son 3 girdi HER ZAMAN
        sonda kalir; sensor satirlari sondan once eklenir/cikarilir.
        Gizli katman BUYURSE yeni norounlarin cikis agirliklari 0 baslar: ag ilk anda
        eskisiyle AYNI davranir, evrim yeni noronlari sonradan devreye alir.
        Gizli katman KUCULURSE fazla noronlar atilir (davranis degisebilir)."""
        new_hidden_size = self.hidden_size if new_hidden_size is None else new_hidden_size
        if new_input_size == self.input_size and new_hidden_size == self.hidden_size:
            return self
        old_s = self.input_size - 3
        new_s = new_input_size - 3
        H0, H1 = self.hidden_size, new_hidden_size
        # 1) sensor satirlari (eski gizli boyutta)
        w1 = np.zeros((new_input_size, H0))
        for k in range(new_s):
            src = 0 if new_s <= 1 else int(round(k * (old_s - 1) / (new_s - 1)))
            src = max(0, min(old_s - 1, src))
            w1[k] = self.w1[src] * (old_s / max(1, new_s))
            if new_s > old_s:
                w1[k] += np.random.normal(0, 0.05, H0)
        w1[new_s:] = self.w1[old_s:]
        w2 = self.w2.copy()
        # 2) gizli katman boyutu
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
        data = {
            "input_size": self.input_size,
            "hidden_size": self.hidden_size,
            "output_size": self.output_size,
            "w1": self.w1.tolist(),
            "w2": self.w2.tolist(),
            "speed_cap": float(getattr(self, "speed_cap", 1.0))
        }
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4)
        print(f"[KAYIT] Yapay zeka ağı '{filename}' dosyasına kaydedildi.")

    @classmethod
    def load_from_file(cls, filename="best_brain.json"):
        if not os.path.exists(filename):
            print(f"[HATA] '{filename}' dosyası bulunamadı!")
            return None
        with open(filename, "r", encoding="utf-8") as f:
            data = json.load(f)
        nn = cls(data["input_size"], data["hidden_size"], data["output_size"])
        nn.w1 = np.array(data["w1"])
        nn.w2 = np.array(data["w2"])
        nn.speed_cap = float(data.get("speed_cap", 1.0))     # eski kayitlarda yok: sinirsiz
        print(f"[YÜKLENDİ] '{filename}' başarıyla yüklendi.")
        return nn