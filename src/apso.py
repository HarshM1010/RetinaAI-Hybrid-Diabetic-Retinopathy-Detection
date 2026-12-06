import json
import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from src.common import ROOT

def main():
    folder=ROOT/'features'; cfg=json.loads((folder/'config.json').read_text()); opt=cfg['apso']
    train=np.load(folder/'train.npz'); val=np.load(folder/'val.npz')
    X,y=train['X'],train['y']; V,z=val['X'],val['y']
    if len(y)>opt['max_samples']:
        X,_,y,_=train_test_split(X,y,train_size=opt['max_samples'],stratify=y,random_state=cfg['seed'])
    scaler=StandardScaler().fit(X); X=scaler.transform(X); V=scaler.transform(V)
    rng=np.random.default_rng(cfg['seed']); n,d=opt['particles'],X.shape[1]
    pos=rng.random((n,d))<.5; vel=np.zeros((n,d)); best=pos.copy(); scores=np.full(n,np.inf)
    global_best=pos[0].copy(); global_score=np.inf; history=[]
    for t in range(opt['iterations']):
        for i,mask in enumerate(pos):
            if not mask.any(): mask[rng.integers(d)]=True
            model=SVC(kernel='rbf',C=1,class_weight='balanced').fit(X[:,mask],y)
            loss=1-f1_score(z,model.predict(V[:,mask]),average='macro',zero_division=0)+opt['feature_penalty']*mask.mean()
            if loss<scores[i]: scores[i]=loss; best[i]=mask.copy()
            if loss<global_score: global_score=loss; global_best=mask.copy()
        # Diversity-adaptive inertia: explore more when particles converge.
        diversity=np.mean(np.minimum(pos.mean(axis=0),1-pos.mean(axis=0)))*2
        w=.4+.5*(1-diversity)
        vel=np.clip(w*vel+1.5*rng.random((n,d))*(best.astype(float)-pos)+1.5*rng.random((n,d))*(global_best.astype(float)-pos),-6,6)
        pos=rng.random((n,d))<1/(1+np.exp(-vel))
        history.append(float(global_score)); print(t+1,global_score,int(global_best.sum()))
    np.save(folder/'feature_mask.npy',global_best)
    out=ROOT/'results'; out.mkdir(exist_ok=True)
    (out/'apso_history.json').write_text(json.dumps(history))
if __name__=='__main__': main()
