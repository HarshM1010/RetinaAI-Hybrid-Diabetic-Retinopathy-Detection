import joblib
from src.common import ROOT
from src.hybrid_features import Extractor
from src.preprocessing import preprocess

LABELS=['No DR','Mild DR','Moderate DR','Severe DR','Proliferative DR']
class Predictor:
    def __init__(self):
        self.bundle=joblib.load(ROOT/'models/radial_svm.joblib'); self.cfg=self.bundle['config']; self.ext=Extractor(self.cfg)
    def predict(self,rgb):
        cfg=self.cfg; img=preprocess(rgb,cfg['image_size'],cfg['kernel_size'],cfg['preprocessing']); x=self.ext.batch(self.ext.transform(img).unsqueeze(0)); grade=int(self.bundle['pipeline'].predict(x[:,self.bundle['mask']])[0]); return grade,LABELS[grade],img
