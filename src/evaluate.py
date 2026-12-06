import joblib, numpy as np, pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, cohen_kappa_score, ConfusionMatrixDisplay, classification_report
from src.common import ROOT

def main():
    test=np.load(ROOT/'features/test.npz'); X,y=test['X'],test['y']; rows=[]
    out=ROOT/'results'; out.mkdir(exist_ok=True)
    for p in sorted((ROOT/'models').glob('*.joblib')):
        b=joblib.load(p); pred=b['pipeline'].predict(X[:,b['mask']]); name=p.stem
        rows.append(dict(model=name,accuracy=accuracy_score(y,pred),macro_f1=f1_score(y,pred,average='macro',zero_division=0),macro_precision=precision_score(y,pred,average='macro',zero_division=0),macro_recall=recall_score(y,pred,average='macro',zero_division=0),qwk=cohen_kappa_score(y,pred,weights='quadratic'),features=int(b['mask'].sum())))
        ConfusionMatrixDisplay.from_predictions(y,pred,labels=range(5),cmap='Blues'); plt.title(name); plt.savefig(out/f'{name}_confusion.png',bbox_inches='tight'); plt.close()
        (out/f'{name}_report.txt').write_text(classification_report(y,pred,labels=range(5),zero_division=0))
    df=pd.DataFrame(rows); df.to_csv(out/'metrics.csv',index=False); print(df.to_string(index=False))
    df.set_index('model')[['accuracy','macro_f1']].plot.bar(); plt.tight_layout(); plt.savefig(out/'comparison.png'); plt.close()
if __name__=='__main__': main()
