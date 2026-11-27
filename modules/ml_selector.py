import numpy as np
from scipy.special import erfc
from sklearn.tree import DecisionTreeClassifier

class AdaptiveModulationSelector:
    """Decision tree trained on approximate uncoded BER policy labels."""
    def __init__(self, target_ber=1e-3, random_state=42):
        self.target_ber = target_ber
        self.model = DecisionTreeClassifier(max_depth=3, random_state=random_state)
        self.trained = False

    @staticmethod
    def approximate_ber(snr_db, scheme):
        s = 10**(np.asarray(snr_db, dtype=float)/10)
        if scheme == "QPSK": return .5*erfc(np.sqrt(s/2))
        if scheme == "16-QAM": return .375*erfc(np.sqrt(s/10))
        raise ValueError("Unsupported modulation")

    def train(self):
        x = np.linspace(-5, 35, 801)
        y = ["16-QAM" if float(self.approximate_ber(v, "16-QAM")) <= self.target_ber else "QPSK" for v in x]
        self.model.fit(x.reshape(-1,1), y)
        self.trained = True
        return self

    def predict(self, snr_db):
        if not self.trained: self.train()
        return str(self.model.predict(np.asarray(snr_db, dtype=float).reshape(-1,1))[0])

    def threshold_db(self):
        if not self.trained: self.train()
        x = np.linspace(-5,35,4001)
        y = self.model.predict(x.reshape(-1,1))
        ids = np.where(y == "16-QAM")[0]
        return float(x[ids[0]]) if len(ids) else None
