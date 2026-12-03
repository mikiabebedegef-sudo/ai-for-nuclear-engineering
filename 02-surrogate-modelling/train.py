"""Reduced-order surrogate of an analytic, dimensionless heat-equation benchmark."""
from pathlib import Path
import json
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import joblib
HERE=Path(__file__).resolve().parent

def train(seed=42):
    rng=np.random.default_rng(seed); x=np.linspace(0,1,81); ts=np.linspace(0,1,31)
    params=np.column_stack([rng.uniform(.05,.35,150),rng.uniform(-.45,.45,150)])
    group=np.repeat(np.arange(len(params)),len(ts)); times=np.tile(ts,len(params)); a,b=params[group].T
    X=np.column_stack([a,b,times]); Y=np.exp(-np.pi**2*a[:,None]*times[:,None])*np.sin(np.pi*x)+b[:,None]*np.exp(-4*np.pi**2*a[:,None]*times[:,None])*np.sin(2*np.pi*x)
    tr,te=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed).split(X,Y,group)); assert not set(group[tr])&set(group[te])
    pca=PCA(n_components=2,svd_solver='full').fit(Y[tr]); z=pca.transform(Y[tr]); recon=pca.inverse_transform(pca.transform(Y[te]))
    models={'ridge':make_pipeline(StandardScaler(),Ridge(alpha=1.0)), 'extra_trees':ExtraTreesRegressor(n_estimators=100,min_samples_leaf=2,random_state=seed,n_jobs=2)}
    pred={};metrics={}
    for name,m in models.items():
        m.fit(X[tr],z); pred[name]=pca.inverse_transform(m.predict(X[te])); e=pred[name]-Y[te];metrics[name]={'rmse':float(np.sqrt(np.mean(e**2))),'mae':float(np.mean(abs(e))),'max_abs_error':float(np.max(abs(e)))}
    # Persistence baseline uses initial field, not held-out targets at later times.
    persist=np.sin(np.pi*x)+X[te,1,None]*np.sin(2*np.pi*x); err=persist-Y[te];metrics['persistence']={'rmse':float(np.sqrt(np.mean(err**2))),'mae':float(np.mean(abs(err))),'max_abs_error':float(np.max(abs(err)))}
    gids=np.unique(group[te]); cases=[]
    for g in gids:
        k=group[te]==g; cases.append(dict(id=int(g),alpha=float(params[g,0]),amplitude=float(params[g,1]),exact=Y[te][k].round(7).tolist(),ridge=pred['ridge'][k].round(7).tolist(),extra_trees=pred['extra_trees'][k].round(7).tolist()))
    checks={'disjoint trajectory groups':not bool(set(group[tr])&set(group[te])),'PCA reconstruction error':np.max(abs(recon-Y[te]))<1e-10,'surrogate beats persistence':metrics['extra_trees']['rmse']<metrics['persistence']['rmse'],'finite predictions':np.isfinite(pred['extra_trees']).all(),'boundary conditions':np.max(abs(pred['extra_trees'][:,[0,-1]]))<1e-12}
    assert all(checks.values()),checks
    out=dict(seed=seed,train_groups=int(len(np.unique(group[tr]))),test_groups=int(len(gids)),x=x.tolist(),times=ts.tolist(),cases=cases,metrics=metrics,variance=pca.explained_variance_ratio_.tolist(),checks={k:bool(v) for k,v in checks.items()})
    (HERE/'results.json').write_text(json.dumps(out,separators=(',',':')));joblib.dump({'pca':pca,'models':models},HERE/'models.joblib');print(metrics);print(out['checks']);return out
if __name__=='__main__':train()
