"""Fit ARX predictors; validate on distinct measured trials, no plant simulation."""
import argparse
import json
from pathlib import Path
import numpy as np


def signed16(x):
    return (x+32768) % 65536-32768


def load(path, step):
    obj = json.loads(path.read_text(encoding='utf8'))
    if not obj['complete'] or obj['error'] or len(obj['rows']) < 600:
        raise ValueError(f'Invalid/incomplete capture: {path}')
    a = np.asarray(obj['rows'], dtype=np.int64)
    if not np.all(np.diff(a[:, 0]) == 1):
        raise ValueError('Capture clock is not contiguous 1ms')
    counts = (a[:, 1]+2**31) % 2**32-2**31
    adc = a[:, 2] & 4095
    y = np.column_stack([counts*360/1040, ((adc-3196+2048) % 4096-2048)*360/4096])
    u = signed16(a[:, 10])
    if np.max(np.abs(u)) > 1000:
        raise ValueError('Applied PWM outside hardware limits')
    k = np.arange(10, len(a)-step, step)
    # Causal 5ms measurement average; command averaged over following interval.
    return np.array([y[i-4:i+1].mean(axis=0) for i in k]), np.array([u[i+1:i+step+1].mean() for i in k])


def rows(y, u, order):
    ks = np.arange(order, len(y)-1)
    x = np.array([np.r_[y[k-order+1:k+1][::-1].ravel(),u[k-order+1:k+1][::-1],1] for k in ks])
    return x, y[ks+1]


def fit(trials, order, ridge):
    pairs = [rows(y,u,order) for y,u in trials]
    x = np.concatenate([a for a,b in pairs]); z = np.concatenate([b for a,b in pairs])
    prior = np.zeros((x.shape[1], 2))
    prior[:2] = np.eye(2)*2; prior[2:4] = -np.eye(2)
    scale = x.std(axis=0); scale[-1] = 1
    scale = np.maximum(scale, 1e-6)
    xs = x/scale
    reg = np.eye(x.shape[1])*ridge; reg[-1,-1] = 0
    delta = np.linalg.lstsq(xs.T@xs+reg, xs.T@(z-x@prior),rcond=1e-8)[0]/scale[:,None]
    return prior+delta


def errors(trial, coef, order, horizons):
    y,u = trial
    result = {}
    for h in horizons:
        err = []
        for k in range(order, len(y)-h):
            history = list(y[k-order+1:k+1])
            # Actual measured future inputs test prediction, NOT closed-loop stability.
            for j in range(h):
                x = np.r_[np.array(history[-order:][::-1]).ravel(),u[k+j-order+1:k+j+1][::-1],1]
                history.append(x@coef)
            err.append(history[-1]-y[k+h])
        err = np.asarray(err)
        result[h] = dict(rmse=np.sqrt(np.mean(err**2,axis=0)).tolist(),
                         p95=np.quantile(np.abs(err),.95,axis=0).tolist())
    return result


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('captures',nargs='+',type=Path)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    trials=[load(p,10) for p in args.captures]
    results=[]
    for order in (2,3,4):
        for ridge in (.01,.1,1,10):
            folds=[]
            for held in range(len(trials)):
                c=fit([t for i,t in enumerate(trials) if i!=held],order,ridge)
                folds.append(errors(trials[held],c,order,(1,3,5,10)))
            score=max(f[5]['rmse'][0] for f in folds)
            results.append(dict(order=order,ridge=ridge,score=score,folds=folds))
    results.sort(key=lambda r:r['score'])
    best=results[0];coef=fit(trials,best['order'],best['ridge'])
    args.out.write_text(json.dumps(dict(sample_ms=10,captures=[str(p) for p in args.captures],
        best=best,coef=coef.tolist(),candidates=results),indent=2),encoding='utf8')
    for r in results[:4]:
        print('order',r['order'],'ridge',r['ridge'],'max 50ms arm RMSE',round(r['score'],3))
        for f in r['folds']:print({h:np.round(v['rmse'],3).tolist() for h,v in f.items()})
