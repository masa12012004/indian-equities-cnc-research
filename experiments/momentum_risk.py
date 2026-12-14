"""Fixed momentum selection with separately trained downside-risk overlays."""
from neural_backtest import *
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
import hashlib

DEST=ROOT/'data/reports/momentum_risk_experiment'
DEST.mkdir(parents=True,exist_ok=True)

def simulate(c,o,decision,exposures,start,end):
    C,O=c.values,o.values; dates=c.index; cash=100000.; shares=np.zeros(C.shape[1],dtype=int); rows=[]; trades=[]
    for j in range(64,len(dates)):
        if not pd.Timestamp(start)<=dates[j]<=pd.Timestamp(end): continue
        i=j-1
        if i in decision:
            chosen=np.argsort(C[i]/C[i-63]-1)[-10:]; equity=cash+shares@O[j]
            desired=np.zeros_like(shares); desired[chosen]=np.floor(equity*.99*exposures[i]/10/O[j,chosen]).astype(int)
            delta=desired-shares
            for k in np.where(delta<0)[0]:
                value=-delta[k]*O[j,k]; fee=value*(.001+.0000307*1.18+.001)+15.34
                cash+=value-fee; shares[k]=desired[k]; trades.append([str(dates[j].date()),c.columns[k],'SELL',int(-delta[k]),value,fee])
            for k in np.where(delta>0)[0]:
                qty=min(int(delta[k]),int(cash/(O[j,k]*1.004))); value=qty*O[j,k]; fee=value*(.001+.00015+.0000307*1.18+.001)
                cash-=value+fee; shares[k]+=qty
                if qty: trades.append([str(dates[j].date()),c.columns[k],'BUY',qty,value,fee])
            assert cash>=-.01
        equity=cash+shares@C[j]; rows.append([dates[j],equity,(shares@C[j])/equity])
    d=pd.DataFrame(rows,columns=['date','equity','exposure']); e=d.equity; peak=np.maximum.accumulate(np.r_[100000,e])[1:]; dd=e/peak-1
    years=(d.date.iloc[-1]-d.date.iloc[0]).days/365.25; cagr=(e.iloc[-1]/100000)**(1/years)-1
    rec=100000+sum(t[4]-t[5] if t[2]=='SELL' else -t[4]-t[5] for t in trades)
    assert abs(rec-cash)<.01 and np.isfinite(e).all() and (e>0).all()
    return d,{'final_equity':float(e.iloc[-1]),'return':float(e.iloc[-1]/100000-1),'cagr':float(cagr),'max_drawdown':float(dd.min()),'calmar':float(cagr/max(-dd.min(),.0001)),'mean_exposure':float(d.exposure.mean()),'costs':float(sum(t[-1] for t in trades))},trades

def main():
    c,o,f,names,dropped=load(); dates=c.index; C,O=c.values,o.values
    decision=[i for i in range(63,len(dates)-1) if dates[i].month!=dates[i+1].month]
    train=np.where(dates<'2022-01-01')[0]; scale=f[train].reshape(-1,5).std(0).clip(.0001); f=np.clip(f/scale,-10,10)
    ts=[i for i in range(63,len(dates)-22,5) if dates[i+21]<pd.Timestamp('2022-01-01')]
    X=np.concatenate([f[i-19:i+1].transpose(1,0,2) for i in ts])
    # Worst future closing mark relative to executable next-open entry.
    y=np.concatenate([np.maximum(0,1-C[i+1:i+22].min(0)/O[i+1]) for i in ts]).astype('float32')
    assert max(dates[i+21] for i in ts)<pd.Timestamp('2022-01-01')
    def tab(x): return np.concatenate([x[:,-1],x.mean(1),x.std(1)],axis=1)
    testx=np.concatenate([f[i-19:i+1].transpose(1,0,2) for i in decision]); pred={}
    models={'Random forest':RandomForestRegressor(n_estimators=150,max_depth=6,min_samples_leaf=100,n_jobs=2,random_state=17),'Gradient boosting':HistGradientBoostingRegressor(max_iter=120,max_leaf_nodes=15,min_samples_leaf=100,l2_regularization=5,random_state=17)}
    import joblib
    for name,m in models.items():
        m.fit(tab(X),y); pred[name]=m.predict(tab(testx)).reshape(len(decision),len(names)); joblib.dump(m,DEST/(name.replace(' ','_')+'.joblib')); print('Trained',name,flush=True)
    predictions=[]
    for seed in [17,29,43]:
        torch.manual_seed(seed); net=LSTM(); opt=torch.optim.Adam(net.parameters(),lr=.001); xt=torch.from_numpy(X); yt=torch.from_numpy(y)
        for epoch in range(12):
            for ids in torch.randperm(len(y)).split(512):
                loss=nn.functional.mse_loss(net(xt[ids]),yt[ids]); opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad(): predictions.append(net(torch.from_numpy(testx)).numpy().reshape(len(decision),len(names)))
        torch.save(net.state_dict(),DEST/f'lstm_seed_{seed}.pt'); print('Trained LSTM seed',seed,flush=True)
    pred['LSTM risk ensemble']=np.mean(predictions,axis=0)
    risk={name:{i:float(np.maximum(pr[k,np.argsort(C[i]/C[i-63]-1)[-10:]],.005).mean()) for k,i in enumerate(decision)} for name,pr in pred.items()}
    settings={}; validation={}; curves={}; results={}; selections=[]
    schedules={'Momentum':{i:1. for i in decision},'Fixed 50% exposure':{i:.5 for i in decision}}
    # Frozen small grid: choose by 2022 Calmar only, never by 2023+ results.
    for name,risks in risk.items():
        choices=[]
        for budget in [.02,.04,.06]:
            expo={i:float(np.clip(budget/risks[i],.25,1)) for i in decision}
            _,met,_=simulate(c,o,decision,expo,'2022-01-01','2022-12-31'); choices.append((met['calmar'],budget,expo,met))
            selections.append({'model':name,'risk_budget':budget,**met})
        best=max(choices,key=lambda z:z[0]); settings[name]=best[1]; validation[name]=best[3]; schedules[name]=best[2]
    for name,expo in schedules.items():
        df,met,trades=simulate(c,o,decision,expo,'2023-01-01','2026-11-09'); curves[name]=df; results[name]=met
        stem=name.replace(' ','_').replace('%','pct'); df.to_csv(DEST/f'{stem}_equity.csv',index=False); pd.DataFrame(trades,columns=['date','symbol','side','shares','gross','cost']).to_csv(DEST/f'{stem}_trades.csv',index=False)
    original=pd.read_csv(ROOT/'data/reports/neural_experiment/Momentum_equity.csv'); assert np.allclose(original.equity,curves['Momentum'].equity,atol=.01),'Baseline reproduction failed'
    fig,axes=plt.subplots(2,1,figsize=(13,9),sharex=True,gridspec_kw={'height_ratios':[2,1]})
    for name,df in curves.items():
        axes[0].plot(df.date,df.equity,label=name,linewidth=1.8)
        peak=np.maximum.accumulate(np.r_[100000,df.equity])[1:]; axes[1].plot(df.date,100*(df.equity/peak-1),label=name)
    axes[0].set_title('Momentum with ML and deep learning risk filters\nResearch comparison: January 2023 – November 2026 | INR 100,000 initial capital')
    axes[0].set_ylabel('Equity (INR), after modelled costs'); axes[0].legend(ncol=2); axes[1].set_ylabel('Drawdown (%)')
    for ax in axes: ax.grid(alpha=.2)
    fig.text(.08,.015,'Training ends 2021; exposure budget selected on 2022 only. Previously examined 2023–2026 period; not a fresh holdout.\nSame momentum stock selection and monthly execution. Survivor universe, fixed slippage, missing-date intersection; simplified simulation.',fontsize=9)
    fig.tight_layout(rect=[0,.06,1,1]); fig.savefig(DEST/'momentum_risk_comparison.png',dpi=180); plt.close(fig)
    pd.DataFrame(selections).to_csv(DEST/'validation_grid.csv',index=False)
    pd.DataFrame(results).T.to_csv(DEST/'metrics.csv')
    manifest={'train_end':'2021-12-31','validation':'2022','evaluation':'2023-01-02 to 2026-11-09, already examined','risk_target':'Maximum future 21-session closing loss versus next-open entry','budget_selection':'Highest 2022 Calmar among 0.02,0.04,0.06','selected_budgets':settings,'results':results,'validation':validation,'names':names,'dropped_dates':dropped,'checks':['Exact original momentum equity reproduction','Cash reconciles to fill ledger','Training target endpoints precede 2022','Finite positive equity; nonnegative cash'],'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (DEST/'results.json').write_text(json.dumps(manifest,indent=2)); print(json.dumps(results,indent=2),flush=True)

if __name__=='__main__': main()
