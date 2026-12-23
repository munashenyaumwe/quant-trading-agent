import argparse, io, zipfile, urllib.request
from pathlib import Path
import pandas as pd
import numpy as np

URL='https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_CSV.zip'

def french(path):
    if not path.exists():
        with urllib.request.urlopen(URL,timeout=40) as response:
            raw=response.read()
        zipfile.ZipFile(io.BytesIO(raw)).testzip()
        path.write_bytes(raw)
    with zipfile.ZipFile(path) as z:
        s=z.read(z.namelist()[0]).decode('latin1').replace('\r','')
    table=s.split('Average Value Weighted Returns -- Monthly')[1].strip().split('\n\n')[0]
    r=pd.read_csv(io.StringIO(table),index_col=0)
    r.columns=r.columns.str.strip()
    r.index=pd.to_datetime(r.index.astype(str),format='%Y%m').to_period('M')
    return r.loc['2000-01':'2026-10'].replace([-99.99,-999],np.nan)/100

def validate(r):
    if len(r)<75 or r.shape[1]<=20 or not r.columns.is_unique:
        raise ValueError('Need 75+ months and >20 distinct assets')
    if not r.index.equals(pd.period_range(r.index[0],periods=len(r),freq='M')):
        raise ValueError('Expected consecutive unique monthly observations')
    if not np.isfinite(r.values).all() or (r<=-1).any().any():
        raise ValueError('Incomplete panel or total loss. Resolve data and delistings first.')

def features(r):
    # At execution month t close, use returns only through t-1.
    past=r.shift(1)
    factors=[(1+past).rolling(k).apply(np.prod,raw=True)-1 for k in (3,6,11)]
    factors.extend([past.rolling(12).std(),past])
    return np.stack([f.rank(axis=1,pct=True).values-.5 for f in factors],axis=2)

def weights(x,r,t):
    # Training row i predicts i+1. Last label available is t-1.
    a=x[t-61:t-1].reshape(-1,x.shape[-1])
    y=r[t-60:t]
    b=(y-y.mean(axis=1,keepdims=True)).ravel()
    beta=np.linalg.solve(a.T@a+10*np.eye(a.shape[1]),a.T@b)
    score=x[t]@beta
    def top(s):
        w=np.zeros(len(s))
        w[np.argsort(-s,kind='stable')[:20]]=.05
        return w
    return {'ridge':top(score),'momentum':top(x[t,:,2]),'equal':np.ones(len(score))/len(score)},score

def run(r,bps=10):
    validate(r)
    if not 0<=bps<=500:
        raise ValueError('Enter 0 to 500 basis points')
    x=features(r)
    drift={k:np.zeros(r.shape[1]) for k in ('ridge','momentum','equal')}
    rows=[]
    for t in range(73,len(r)):
        targets,scores=weights(x,r.values,t)
        if t==len(r)-1:
            break
        ret=r.values[t+1]
        for name,w in targets.items():
            traded=abs(w-drift[name]).sum()
            gross=w@ret
            net=(1-traded*bps/10000)*(1+gross)-1
            rows.append([str(r.index[t+1]),name,net,traded])
            drift[name]=w*(1+ret)/(1+gross)
    plan=pd.DataFrame(dict(score=scores,prior=drift['ridge'],target=targets['ridge']),index=r.columns)
    plan['change']=plan.target-plan.prior
    plan['target_usd_at_20k']=20000*plan.target
    return pd.DataFrame(rows,columns=['month','strategy','net','traded']),plan.sort_values('score',ascending=False)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--csv')
    p.add_argument('--cache',default='industries.zip')
    p.add_argument('--bps',type=float,default=10)
    p.add_argument('--out',default='results')
    args=p.parse_args()
    if args.csv:
        r=pd.read_csv(args.csv,index_col=0)
        r.index=pd.PeriodIndex(r.index,freq='M')
    else:
        r=french(Path(args.cache))
    log,plan=run(r,args.bps)
    out=Path(args.out)
    out.mkdir(exist_ok=True,parents=True)
    log.to_csv(out/'monthly.csv',index=False)
    plan.to_csv(out/'paper_targets.csv',index_label='asset')
    v=log.pivot(index='month',columns='strategy',values='net')
    wealth=(1+v).cumprod()
    summary=pd.DataFrame(dict(CAGR=wealth.iloc[-1]**(12/len(v))-1,
        volatility=v.std()*np.sqrt(12),max_drawdown=(wealth/wealth.cummax().clip(lower=1)-1).min(),
        ending_usd=wealth.iloc[-1]*20000))
    summary.to_csv(out/'summary.csv')
    print(v.index[0],v.index[-1],args.bps,'bps per dollar traded')
    print(summary.round(4))
    print('Historical paper targets as of',r.index[-1], 'in',out)

if __name__=='__main__':
    main()
