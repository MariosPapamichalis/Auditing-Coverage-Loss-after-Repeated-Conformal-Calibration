"""Audit coordinates obtained solely from development outcome risks and the observed record."""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/'engine'))
import audit
class FeatureGame(audit.Game):
    def __init__(self, args):
        super().__init__(args)
        self.family=np.repeat(np.arange(5, dtype=np.int32),256)
        self.feature_risk=np.load(args.data)['feature_risk']
    def coordinates(self, ids, ranks, pars, mode):
        saved=self.risk
        try:
            self.risk=self.feature_risk
            return super().coordinates(ids,ranks,pars,mode)
        finally:
            self.risk=saved
