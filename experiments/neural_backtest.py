"""Reproducible research experiment; never reads or writes live account state."""
from pathlib import Path
import sys, json, random, site
ROOT = Path(__file__).resolve().parents[1]
VENV_PACKAGES = ROOT.parent / 'venv' / 'Lib' / 'site-packages'
if VENV_PACKAGES.is_dir():
    insertion = next((i for i,p in enumerate(sys.path) if 'site-packages' in p),len(sys.path))
    sys.path.insert(insertion, str(VENV_PACKAGES))
    site.addsitedir(str(VENV_PACKAGES))
import numpy as np
import pandas as pd
import torch
from torch import nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
torch.set_num_threads(2)
torch.manual_seed(17); np.random.seed(17); random.seed(17)
OUT = ROOT / 'data/reports/neural_experiment'
OUT.mkdir(parents=True, exist_ok=True)

def load():
    frames = {}
    for p in (ROOT/'data/raw').glob('*.csv'):
        try:
            d = pd.read_csv(p)
            if not {'datetime','open','close','volume'} <= set(d): continue
            d['date'] = pd.to_datetime(d.datetime).dt.normalize()
            d = d.sort_values('date').drop_duplicates('date').set_index('date')
            tr = d.loc['2017':'2021']
            if len(tr) >= 1000 and (tr.close > 0).all(): frames[p.stem] = d
        except Exception: continue
    names = sorted(frames, key=lambda s: (frames[s].loc['2017':'2021','close'] * frames[s].loc['2017':'2021','volume']).median(), reverse=True)[:40]
    close = pd.DataFrame({s:frames[s].close for s in names}).sort_index().loc['2017':]
    close = close.loc[:'2026-11-09']
    op = pd.DataFrame({s:frames[s].open for s in names}).reindex(close.index)
    # Intersection avoids fictitious fills on missing bars; report discarded dates.
    keep = close.notna().all(axis=1) & op.notna().all(axis=1) & (op>0).all(axis=1)
    dropped = int((~keep).sum()); close=close[keep]; op=op[keep]
    r = close.pct_change()
    feats = np.stack([r.values,close.pct_change(5).values,close.pct_change(21).values,close.pct_change(63).values,r.rolling(21).std().values],axis=-1)
    print('Universe',len(names),'sessions',len(close),'dropped incomplete sessions',dropped,flush=True)
    return close,op,np.nan_to_num(feats).astype('float32'),names,dropped

class LSTM(nn.Module):
    def __init__(self):
        super().__init__(); self.rnn=nn.LSTM(5,16,batch_first=True); self.head=nn.Linear(16,1)
    def forward(self,x): return self.head(self.rnn(x)[0][:,-1]).squeeze(-1)

def run():
    c,o,f,names,dropped=load(); dates=c.index; C=c.values; O=o.values
    train=(dates<'2022-01-01'); scale=f[train].reshape(-1,5).std(axis=0).clip(.0001)
    f=np.clip(f/scale,-10,10)
    assert dates.is_monotonic_increasing and dates.is_unique
    # Label ends inside training. All sequences end on decision close.
    ts=[i for i in range(63,len(dates)-22,5) if dates[i+22] < pd.Timestamp('2022-01-01')]
    X=np.concatenate([f[i-19:i+1].transpose(1,0,2) for i in ts])
    y=np.concatenate([(O[i+22]/O[i+1]-1) for i in ts]).clip(-.5,.5).astype('float32')
    model=LSTM(); opt=torch.optim.Adam(model.parameters(),lr=.002)
    xt=torch.from_numpy(X); yt=torch.from_numpy(y)
    for epoch in range(12):
        perm=torch.randperm(len(y)); losses=[]
        for ids in perm.split(512):
            loss=nn.functional.smooth_l1_loss(model(xt[ids]),yt[ids]); opt.zero_grad(); loss.backward(); opt.step(); losses.append(loss.item())
        print('LSTM epoch',epoch+1,'loss',np.mean(losses),flush=True)
    model.eval(); scores={}
    # Last observed close of each month; next available open is the execution.
    decision=[i for i in range(63,len(dates)-1) if dates[i].month != dates[i+1].month]
    with torch.no_grad():
        for i in decision: scores[i]=model(torch.from_numpy(f[i-19:i+1].transpose(1,0,2))).numpy()
    momentum={i:np.argsort(C[i]/C[i-63]-1)[-10:] for i in decision}
    states={i:np.r_[f[i].mean(axis=0),f[i,:,3].std()].astype('float32') for i in decision}
    q=nn.Sequential(nn.Linear(7,32),nn.Tanh(),nn.Linear(32,3)); target=nn.Sequential(nn.Linear(7,32),nn.Tanh(),nn.Linear(32,3)); target.load_state_dict(q.state_dict())
    optimizer=torch.optim.Adam(q.parameters(),lr=.001); memory=[]
    pairs=[(a,b) for a,b in zip(decision,decision[1:]) if dates[b+1]<pd.Timestamp('2022-01-01')]
    exposures=[0.,.5,1.]
    for episode in range(180):
        prev=0.; total=0.
        for a,b in pairs:
            st=np.r_[states[a],prev].astype('float32')
            with torch.no_grad(): action=int(q(torch.from_numpy(st)).argmax())
            if np.random.rand()<max(.05,1-episode/150): action=np.random.randint(3)
            exposure=exposures[action]
            rr=(O[b+1,momentum[a]]/O[a+1,momentum[a]]-1).mean()
            reward=exposure*rr-.006*max(prev,exposure)-.5*(exposure*rr)**2
            nxt=np.r_[states[b],exposure].astype('float32'); memory.append((st,action,reward,nxt,b==pairs[-1][1])); memory=memory[-10000:]
            if len(memory)>=64:
                batch=random.sample(memory,64); s,act,re,ns,done=map(np.array,zip(*batch))
                with torch.no_grad(): goal=torch.tensor(re,dtype=torch.float32)+.95*target(torch.tensor(ns)).max(1).values*torch.tensor(~done)
                loss=nn.functional.smooth_l1_loss(q(torch.tensor(s)).gather(1,torch.tensor(act)[:,None]).squeeze(),goal)
                optimizer.zero_grad(); loss.backward(); optimizer.step()
            prev=exposure; total+=reward
        if episode%10==0: target.load_state_dict(q.state_dict())
        if episode%30==0: print('DQN episode',episode,'training reward',total,flush=True)
    torch.save({'lstm':model.state_dict(),'dqn':q.state_dict(),'scale':scale,'names':names},OUT/'models.pt')
    def backtest(kind,start,end):
        cash=100000.; shares=np.zeros(len(names),dtype=int); curve=[]; ledger=[]; prev=0.
        for j in range(64,len(dates)):
            if dates[j]<pd.Timestamp(start) or dates[j]>pd.Timestamp(end): continue
            i=j-1
            if i in scores:
                equity=cash+shares@O[j]
                if kind=='LSTM': chosen=np.argsort(scores[i])[-10:]; exposure=1.
                elif kind=='DQN':
                    with torch.no_grad(): action=int(q(torch.tensor(np.r_[states[i],prev].astype('float32'))).argmax())
                    exposure=exposures[action]; chosen=momentum[i]; prev=exposure
                else: chosen=momentum[i]; exposure=1.
                desired=np.zeros(len(names),dtype=int); desired[chosen]=np.floor(equity*.99*exposure/10/O[j,chosen]).astype(int)
                delta=desired-shares
                for k in np.where(delta<0)[0]:
                    value=-delta[k]*O[j,k]; fee=value*(.001+(.0000297+.000001)*1.18+.001)+15.34
                    cash+=value-fee; shares[k]=desired[k]; ledger.append([str(dates[j].date()),names[k],'SELL',int(-delta[k]),value,fee])
                for k in np.where(delta>0)[0]:
                    qty=min(int(delta[k]),int(cash/(O[j,k]*1.004))); value=qty*O[j,k]; fee=value*(.001+.00015+(.0000297+.000001)*1.18+.001)
                    cash-=value+fee; shares[k]+=qty; ledger.append([str(dates[j].date()),names[k],'BUY',qty,value,fee])
                assert cash>=-.01
            curve.append([dates[j],cash+shares@C[j]])
        df=pd.DataFrame(curve,columns=['date','equity']); eq=df.equity; ret=eq.pct_change().dropna(); years=(df.date.iloc[-1]-df.date.iloc[0]).days/365.25
        assert np.isfinite(eq).all() and (eq>0).all()
        reconstructed_cash=100000+sum((x[4]-x[5]) if x[2]=='SELL' else (-x[4]-x[5]) for x in ledger)
        assert abs(reconstructed_cash-cash)<.01
        metrics={'final_equity':float(eq.iloc[-1]),'total_return':float(eq.iloc[-1]/100000-1),'cagr':float((eq.iloc[-1]/100000)**(1/years)-1),'max_drawdown':float((eq/eq.cummax()-1).min()),'sharpe_rf0':float(ret.mean()/ret.std()*np.sqrt(252)),'costs':sum(x[-1] for x in ledger),'fills':len(ledger)}
        return df,metrics,ledger
    results={}; curves={}
    for kind in ['LSTM','DQN','Momentum']:
        df,m,ledger=backtest(kind,'2023-01-01',str(dates[-1].date())); results[kind]=m; curves[kind]=df
        df.to_csv(OUT/(kind+'_equity.csv'),index=False); pd.DataFrame(ledger,columns=['date','symbol','side','shares','gross','cost']).to_csv(OUT/(kind+'_trades.csv'),index=False)
        _,validation,_=backtest(kind,'2022-01-01','2022-12-31'); results[kind]['validation_2022']=validation
    for kind in ['LSTM','DQN']:
        fig,ax=plt.subplots(figsize=(12,6)); df=curves[kind]; m=results[kind]
        ax.plot(df.date,df.equity,label=kind+' net equity',linewidth=2)
        ax.plot(curves['Momentum'].date,curves['Momentum'].equity,label='Momentum baseline (same costs)',alpha=.7)
        ax.axhline(100000,color='gray',linestyle=':'); ax.set_title(f'{kind} | Untouched test: {df.date.iloc[0]:%d %b %Y} to {df.date.iloc[-1]:%d %b %Y}\nReturn {m["total_return"]:.1%} | CAGR {m["cagr"]:.1%} | max drawdown {m["max_drawdown"]:.1%}')
        ax.set_ylabel('Portfolio value (INR)'); ax.grid(alpha=.2); ax.legend(); fig.text(.08,.02,'Research simulation: 40 stocks selected using 2017–2021 liquidity; current-survivor universe. Costs include 10 bps slippage/side.\nTrain through 2021; validation 2022; fixed settings; monthly next-open execution; unrealised positions marked to last close.',fontsize=9)
        fig.tight_layout(rect=[0,.08,1,1]); fig.savefig(OUT/(kind+'_equity.png'),dpi=180); plt.close(fig)
    manifest={'seed':17,'universe':names,'dropped_incomplete_dates':dropped,'test_end':str(dates[-1].date()),'results':results,'limitations':['Current-survivor universe; no historical constituents','Fixed 10 bps per-side slippage, not measured fills','No circuit, dividend cashflow, stop-loss or market impact simulation','Common complete-date intersection may omit trading sessions','One seed and fixed configurations; exploratory results','LSTM ranks stocks; DQN controls momentum basket exposure; different decision tasks','Open positions are not liquidated at the final mark']}
    (OUT/'results.json').write_text(json.dumps(manifest,indent=2)); print(json.dumps(manifest,indent=2),flush=True)

if __name__=='__main__': run()
