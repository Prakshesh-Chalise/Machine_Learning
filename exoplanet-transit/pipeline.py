"""Transit vetting using known ephemerides; demo data are synthetic."""
import argparse, json, warnings
from pathlib import Path
from urllib.parse import urlencode
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, ConfusionMatrixDisplay, balanced_accuracy_score
from sklearn.dummy import DummyClassifier
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

FEATURES = ['depth','duration_fraction','snr','secondary_ratio','shape_ratio']
SEED = 42

def preprocess(t, f):
    t, f = np.asarray(t), np.asarray(f)
    good = np.isfinite(t) & np.isfinite(f)
    t, f = t[good], f[good]
    order = np.argsort(t); t, f = t[order], f[order]
    if len(t) < 31 or np.median(f) <= 0: raise ValueError('Insufficient valid flux')
    f = f / np.median(f)
    # Work on contiguous segments so the filter does not bridge quarter gaps.
    dt = np.median(np.diff(t)); cuts = np.where(np.diff(t)>max(0.5, 10*dt))[0]+1
    flat = np.full(len(f), np.nan)
    for idx in np.split(np.arange(len(t)), cuts):
        if len(idx)<31: continue
        w = min(301, len(idx) if len(idx)%2 else len(idx)-1)
        trend = savgol_filter(f[idx], w, 2)
        flat[idx] = f[idx]/np.where(trend>0, trend, np.nan)
    ok = np.isfinite(flat)
    return t[ok], f[ok], flat[ok]

def phase_fold(t, period, epoch):
    if not np.isfinite(period) or period <= 0: raise ValueError('Invalid period')
    return ((t-epoch)/period+0.5)%1-0.5

def extract(t, f, period, epoch, duration_hours):
    t, raw, flat = preprocess(t,f)
    p = phase_fold(t,period,epoch)
    half = np.clip(duration_hours/24/period/2, 0.003, 0.10)
    inside = np.abs(p)<half; outside = (np.abs(p)>2*half)&(np.abs(p)<0.5-2*half)
    secondary = np.abs(p)>0.5-half; center = np.abs(p)<half/2
    if min(inside.sum(),outside.sum(),secondary.sum(),center.sum())<5: raise ValueError('Insufficient transit samples')
    base = np.median(flat[outside]); depth = base-np.median(flat[inside]); noise = max(1e-7,1.4826*np.median(np.abs(flat[outside]-base)))
    # Duration estimate from binned flux below half-depth near phase zero.
    edges=np.linspace(-2*half,2*half,25); bins=np.digitize(p,edges)-1
    widths=sum(np.any(bins==i) and np.median(flat[bins==i])<base-max(depth,0)/2 for i in range(24))
    denom=max(abs(depth), noise)
    features=[depth,widths*(edges[1]-edges[0]),depth/noise*np.sqrt(inside.sum()),(base-np.median(flat[secondary]))/denom,(base-np.median(flat[center]))/denom]
    return features,(t,raw,flat,p)

def synthetic(n=400):
    rng=np.random.default_rng(SEED)
    for i in range(n):
        y=i%2; period=rng.uniform(2,9); epoch=rng.uniform(0,period); hours=rng.uniform(2,7)
        t=np.arange(0,90,0.04); p=phase_fold(t,period,epoch); h=hours/24/period/2
        depth=rng.uniform(.0006,.012); noise=rng.uniform(.0005,.003)
        primary=np.clip((1-np.abs(p)/h)*(4 if y else rng.uniform(1,4)),0,1)
        secondary=np.clip((1-(.5-np.abs(p))/h)*2,0,1)
        ratio=rng.uniform(0,.25) if y else rng.uniform(0,1)
        f=1+.004*np.sin(t/7+rng.uniform(0,6))-depth*primary-depth*ratio*secondary+rng.normal(0,noise,len(t))
        yield str(i),y,t,f,period,epoch,hours

def kepler(limit, out):
    import lightkurve as lk
    q="select kepid,kepoi_name,koi_disposition,koi_period,koi_time0bk,koi_duration from cumulative where koi_disposition in ('CONFIRMED','FALSE POSITIVE') and koi_period>0 and koi_duration>0 and koi_time0bk is not null"
    url='https://exoplanetarchive.ipac.caltech.edu/TAP/sync?'+urlencode({'query':q,'format':'csv'})
    catalog=pd.read_csv(url).dropna().sample(frac=1,random_state=SEED).drop_duplicates('kepid')
    catalog.to_csv(out/'catalog_snapshot.csv',index=False)
    counts={0:0,1:0}; failures=[]
    for row in catalog.itertuples():
        y=int(row.koi_disposition=='CONFIRMED')
        if counts[y]>=limit: continue
        try:
            search=lk.search_lightcurve(f'KIC {row.kepid}',mission='Kepler',author='Kepler',exptime=1800)
            if len(search)==0: raise ValueError('No long cadence data')
            lc=search[:4].download_all(quality_bitmask='default').stitch()
            t=np.asarray(lc.time.tdb.jd)-2454833.0; f=np.asarray(lc.flux.value)
            extract(t,f,row.koi_period,row.koi_time0bk,row.koi_duration)
        except Exception as e:
            failures.append({'target':row.kepid,'error':str(e)}); continue
        counts[y]+=1
        yield str(row.kepid),y,t,f,row.koi_period,row.koi_time0bk,row.koi_duration
        if min(counts.values())>=limit: break
    pd.DataFrame(failures,columns=['target','error']).to_csv(out/'download_failures.csv',index=False)

def run(mode='demo',limit=40,out=Path('results/demo')):
    out=Path(out); out.mkdir(parents=True,exist_ok=True); rows=[]; examples={}
    for target,y,t,f,period,epoch,hours in synthetic() if mode=='demo' else kepler(limit,out):
        try: x, arrays=extract(t,f,period,epoch,hours)
        except ValueError: continue
        rows.append([target,y,*x]); examples.setdefault(y,arrays)
    df=pd.DataFrame(rows,columns=['target','label',*FEATURES]); df.to_csv(out/'features.csv',index=False)
    if df.label.value_counts().reindex([0,1],fill_value=0).min()<10: raise RuntimeError('Need at least 10 usable targets per class')
    train,test=train_test_split(df,test_size=.2,stratify=df.label,random_state=SEED)
    model=RandomForestClassifier(n_estimators=200,min_samples_leaf=3,class_weight='balanced',random_state=SEED,n_jobs=-1)
    model.fit(train[FEATURES],train.label); pred=model.predict(test[FEATURES]); dummy=DummyClassifier(strategy='most_frequent').fit(train[FEATURES],train.label)
    metrics=classification_report(test.label,pred,labels=[0,1],target_names=['false_positive','planet'],output_dict=True,zero_division=0)
    metrics.update(mode=mode,train_n=len(train),test_n=len(test),baseline_balanced_accuracy=balanced_accuracy_score(test.label,dummy.predict(test[FEATURES])))
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2)); joblib.dump(model,out/'model.joblib')
    test.assign(prediction=pred,planet_probability=model.predict_proba(test[FEATURES])[:,1]).to_csv(out/'predictions.csv',index=False)
    fig,ax=plt.subplots(figsize=(5,4)); ConfusionMatrixDisplay.from_predictions(test.label,pred,display_labels=['False positive','Planet'],ax=ax,colorbar=False); ax.set_title(f'{mode.title()} — held-out targets'); fig.tight_layout(); fig.savefig(out/'confusion.png',dpi=160); plt.close(fig)
    t,raw,flat,p=examples[1]; fig,axs=plt.subplots(3,1,figsize=(8,6)); axs[0].plot(t,raw,'.',ms=1); axs[0].set(xlabel='Time (days)',ylabel='Flux',title='Normalized raw flux'); axs[1].plot(t,flat,'.',ms=1); axs[1].set(xlabel='Time (days)',ylabel='Flux',title='Detrended flux'); axs[2].plot(p,flat,'.',ms=1,alpha=.45); axs[2].set(xlim=(-.15,.15),xlabel='Orbital phase',ylabel='Flux',title='Phase-folded transit'); fig.suptitle(f'{mode.title()} example — planet class'); fig.tight_layout(); fig.savefig(out/'lightcurve.png',dpi=160); plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,3)); ax.barh(FEATURES,model.feature_importances_); ax.set_xlabel('Random forest impurity importance'); fig.tight_layout(); fig.savefig(out/'importance.png',dpi=160); plt.close(fig)
    print(json.dumps(metrics,indent=2)); return metrics

if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--mode',choices=['demo','kepler'],default='demo'); parser.add_argument('--per-class',type=int,default=40); parser.add_argument('--out',type=Path); a=parser.parse_args(); run(a.mode,a.per_class,a.out or Path('results')/a.mode)
