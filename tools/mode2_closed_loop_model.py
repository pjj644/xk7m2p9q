"""Identify response to independent additive inputs with the balance loop live."""
import argparse
import json
from pathlib import Path
import numpy as np


def s32(x):
    return (x+2**31) % 2**32-2**31


def load(path):
    obj=json.loads(path.read_text(encoding='utf8'))
    if not obj['complete'] or obj['error']:
        raise ValueError(f'Invalid capture {path}')
    a=np.asarray(obj['rows'],dtype=np.int64)
    if len(a)<600 or not np.all(np.diff(a[:,0])==1):
        raise ValueError('Insufficient/noncontiguous capture')
    scale=180/np.pi/65536
    x=np.column_stack([s32(a[:,1])*360/1040-s32(a[:,7])*scale/.26,
                       s32(a[:,3])*scale,s32(a[:,5])*scale/.26,s32(a[:,4])*scale])
    e=((a[:,11]>>24)+128)%256-128
    k=np.arange(10,len(a)-10,10)
    x=np.array([np.mean(x[i-4:i+1],axis=0) for i in k])
    e=np.array([np.mean(e[i+1:i+11]) for i in k])
    return x,e


def design(trial):
    x,e=trial
    ks=np.arange(1,len(x)-1)
    features=np.array([np.r_[x[k],x[k-1],e[k],e[k-1],1] for k in ks])
    return features,x[ks+1]


def fit(trials,ridge):
    pairs=[design(t) for t in trials]
    x=np.concatenate([p[0] for p in pairs]);y=np.concatenate([p[1] for p in pairs])
    prior=np.zeros((11,4));prior[:4]=np.eye(4)
    sc=np.maximum(np.std(x,axis=0),1e-6);sc[-1]=1
    xs=x/sc;reg=np.eye(11)*ridge;reg[-1,-1]=0
    delta=np.linalg.lstsq(xs.T@xs+reg,xs.T@(y-x@prior),rcond=1e-8)[0]/sc[:,None]
    return prior+delta


def evaluate(trial,c,horizon):
    x,e=trial;errors=[]
    for k in range(1,len(x)-horizon):
        now,previous=x[k].copy(),x[k-1].copy()
        for j in range(horizon):
            nxt=np.r_[now,previous,e[k+j],e[k+j-1],1]@c
            previous,now=now,nxt
        errors.append(now-x[k+horizon])
    errors=np.array(errors)
    return dict(rmse=np.sqrt(np.mean(errors**2,axis=0)).tolist(),
                p95=np.quantile(abs(errors),.95,axis=0).tolist())


def state_space(c):
    a=np.zeros((9,9));b=np.zeros(9);d=np.zeros(9)
    a[:4,:8]=c[:8].T;a[:4,8]=c[9];b[:4]=c[8];d[:4]=c[10]
    a[4:8,:4]=np.eye(4);b[8]=1
    return a,b,d


def predictive_gain(a,b,d,horizon):
    # Performance scales follow the original 0.5deg position, 3deg pole and
    # 2deg/s arm-stop requirements. One constant correction is optimized.
    q=np.diag([1/.5**2,1/3**2,1/2**2,1/10**2])
    p=np.eye(9);g=np.zeros(9);offset=np.zeros(9)
    numerator=np.zeros(9);constant=0.;denominator=0.;forecasts=[]
    for j in range(horizon):
        p=a@p;g=a@g+b;offset=a@offset+d
        forecasts.append(dict(p=p[1].tolist(),g=float(g[1]),d=float(offset[1])))
        numerator+=g[:4]@q@p[:4];constant+=g[:4]@q@offset[:4]
        denominator+=g[:4]@q@g[:4]+1/16**2
    denominator+=1/8**2
    numerator[8]-=1/8**2
    return (-numerator/denominator).tolist(),float(-constant/denominator),forecasts


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('captures',nargs='+',type=Path);p.add_argument('--out',required=True,type=Path)
    args=p.parse_args();trials=[load(p) for p in args.captures]
    results=[]
    for ridge in (.01,.1,1,10):
        folds=[]
        for held in range(len(trials)):
            c=fit([t for i,t in enumerate(trials) if i!=held],ridge)
            folds.append({h:evaluate(trials[held],c,h) for h in (1,3,5,10)})
        score=max(f[3]['rmse'][0] for f in folds)
        results.append(dict(ridge=ridge,score=score,folds=folds))
    results.sort(key=lambda r:r['score']);best=results[0]
    c=fit(trials,best['ridge']);a,b,d=state_space(c)
    gain,constant,forecasts=predictive_gain(a,b,d,3)
    result=dict(captures=[str(p) for p in args.captures],sample_ms=10,best=best,
                candidates=results,coef=c.tolist(),a=a.tolist(),b=b.tolist(),d=d.tolist(),
                predictive_gain=gain,predictive_constant=constant,forecasts=forecasts)
    args.out.write_text(json.dumps(result,indent=2),encoding='utf8')
    print('selected',best['ridge'],'max30ms arm RMSE',best['score'])
    for f in best['folds']:print({h:np.round(v['rmse'],3).tolist() for h,v in f.items()})
    print('eigenvalue magnitudes',np.round(abs(np.linalg.eigvals(a)),3).tolist())
    print('30ms correction response degrees/PWM',forecasts[-1]['g'],'F',np.round(gain,5).tolist(),'bias',constant)
