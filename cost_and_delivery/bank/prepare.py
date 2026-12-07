"""Chronological preprocessing. Scenario outcomes are read only after audit tables are sealed."""
import hashlib, io, json, sys, zipfile
from itertools import islice
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier,HistGradientBoostingClassifier
import joblib
D=Path(__file__).resolve().parent
TRAIN=18535;PUBLIC=20594;RISK=22653;DEV=24712;ENROLL=30891;TEST=37069
def rows(stop):
    assert stop<=TEST
    with zipfile.ZipFile(D/'source.zip') as z, zipfile.ZipFile(io.BytesIO(z.read('bank-additional.zip'))) as w:
        with w.open('bank-additional/bank-additional-full.csv') as f:
            # Only the designated CSV header and exact chronological prefix go to the parser.
            data=b''.join(islice(f,stop+1))
    df=pd.read_csv(io.BytesIO(data),sep=';')
    assert len(df)==stop
    return df
def get_models(df):
    X=df.drop(columns=['duration','y'])
    categorical=list(X.select_dtypes(exclude='number').columns); numeric=list(X.select_dtypes(include='number').columns)
    prep=ColumnTransformer([('category',OneHotEncoder(handle_unknown='ignore',sparse_output=False),categorical),
        ('numeric',make_pipeline(SimpleImputer(strategy='median'),StandardScaler()),numeric)])
    A=prep.fit_transform(X[:TRAIN]); Y=(df.y[:TRAIN]=='yes').to_numpy().astype(int)
    fitted=[m.fit(A,Y) for m in [LogisticRegression(C=1,max_iter=500,random_state=61206),
            RandomForestClassifier(n_estimators=150,min_samples_leaf=10,n_jobs=2,random_state=61206),
            HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=15,min_samples_leaf=30,early_stopping=False,random_state=61206)]]
    return prep,fitted
def predict(model,df):
    prep,models=model; A=prep.transform(df.drop(columns=['duration','y']))
    ps=[m.predict_proba(A)[:,1] for m in models]
    p=np.stack([*ps,(ps[0]+ps[2])/2,np.mean(ps,axis=0)],axis=1)
    return np.stack((p,1-p),axis=2)
def true_scores(scores,df):
    return scores[np.arange(len(df)),:,(df.y=='yes').astype(int)]
def encode(x,grid):
    return np.column_stack([np.searchsorted(grid[j],x[:,j],side='left')+256*j for j in range(5)]).astype('int32')
def true_risk(te,g):
    return np.concatenate([1-np.searchsorted(np.sort(te[:,j]),g[j],side='right')/len(te) for j in range(5)])
def width(scores,g):
    return np.concatenate([np.searchsorted(np.sort(scores[:,j,:],axis=None),g[j],side='right')/len(scores) for j in range(5)])
def fit():
    df=rows(ENROLL);mdl=get_models(df)
    joblib.dump(mdl,D/'models.joblib',compress=1)
    allscores=predict(mdl,df.iloc[TRAIN:].copy()); t=true_scores(allscores,df.iloc[TRAIN:])
    dev=t[PUBLIC-TRAIN:RISK-TRAIN]
    g=np.column_stack((np.quantile(dev,np.arange(1,256)/256,axis=0,method='higher').T,np.full(5,np.inf)))
    feature=true_risk(dev,g); cost=width(allscores[:PUBLIC-TRAIN],g)
    for name,start,end in [('dev',RISK,DEV),('enroll',DEV,ENROLL)]:
        obj=dict(risk=feature,feature_risk=feature,cost=cost,metric_width=cost,scores=encode(t[start-TRAIN:end-TRAIN],g))
        np.savez_compressed(D/(name+'.npz'),**obj)
    np.save(D/'grids.npy',g)
    print('dev/enrollment ready',flush=True)
def target():
    assert (D/'SEAL.json').exists()
    df=rows(TEST).iloc[ENROLL:].copy()
    mdl=joblib.load(D/'models.joblib'); sp=predict(mdl,df); g=np.load(D/'grids.npy')
    ref=np.load(D/'enroll.npz'); obj={k:ref[k] for k in ref.files}
    obj.update(risk=true_risk(true_scores(sp,df),g),metric_width=width(sp,g))
    np.savez_compressed(D/'scenario.npz',**obj)
    print('scenario constructed for sealed tables',len(df))
if __name__=='__main__':
    {'train':fit,'scenario':target}[sys.argv[1]]()
