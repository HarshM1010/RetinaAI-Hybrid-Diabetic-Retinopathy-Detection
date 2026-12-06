import json, joblib, numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from src.common import ROOT

def main():
    folder=ROOT/'features'; cfg=json.loads((folder/'config.json').read_text()); train=np.load(folder/'train.npz'); val=np.load(folder/'val.npz')
    X=np.concatenate([train['X'],val['X']]); y=np.concatenate([train['y'],val['y']]); mask=np.load(folder/'feature_mask.npy')
    seed=cfg['seed']; out=ROOT/'models'; out.mkdir(exist_ok=True)
    models={'radial_svm':SVC(kernel='rbf',C=1,class_weight='balanced'), 'linear_svm':LinearSVC(class_weight='balanced',random_state=seed), 'random_forest':RandomForestClassifier(n_estimators=150,class_weight='balanced',random_state=seed,n_jobs=-1), 'decision_tree':DecisionTreeClassifier(class_weight='balanced',random_state=seed), 'naive_bayes':GaussianNB()}
    for name,model in models.items():
        pipe=make_pipeline(StandardScaler(),model); pipe.fit(X[:,mask],y)
        joblib.dump({'pipeline':pipe,'mask':mask,'config':cfg},out/f'{name}.joblib'); print('Saved',name)
    for name,selection in [('googlenet_only',np.arange(X.shape[1])<1000),('resnet_only',np.arange(X.shape[1])>=1000),('hybrid_no_apso',np.ones(X.shape[1],dtype=bool))]:
        pipe=make_pipeline(StandardScaler(),SVC(kernel='rbf',C=1,class_weight='balanced')).fit(X[:,selection],y)
        joblib.dump({'pipeline':pipe,'mask':selection,'config':cfg},out/f'{name}.joblib')
if __name__=='__main__': main()
