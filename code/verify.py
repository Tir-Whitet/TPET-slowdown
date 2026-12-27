"""Read only. Compare figure-ready numbers against archived tables and manuscript rounding."""
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
from analysis import trends,bridge
from scipy.stats import pearsonr
B=Path(__file__).resolve().parents[1]/'data'
def read(name):
    return pd.read_csv(B/(name+'.csv'),float_precision='round_trip')
def eq(a,b,tol=1e-10):
    np.testing.assert_allclose(a,b,rtol=1e-10,atol=tol)
def fit(df,col,method='OLS'):
    df=df.sort_values('year')
    np.testing.assert_array_equal(df.year,np.arange(1982,2023))
    v=trends.segmented(df.year,df[col],'W2',method)
    assert (v['n_pre'],v['n_post'])==(16,21)
    return np.array([v[k] for k in ('pre_slope','post_slope','delta_slope')])
def verify():
    ctx=read('F01_validated_context')
    et=read('F01_core5_monthly_ET_climatology')
    for g,expected in [(ctx[ctx.record_type=='monthly_P_product'],.800),(et[et.series_type=='core5_summary'],.713)]:
        f=g.sort_values('month').value_mm_month.to_numpy()
        frac=f[4:9].sum()/f.sum()
        print('F1',frac)
        eq(frac,expected,.0005)
    climate=read('04_F2_climate_series')
    for var,df in climate[climate.aggregation=='May-September'].groupby('variable'):
        v=fit(df,'value')
        print('F2',var,v)
        if var=='P':eq(v[:2].round(2),[-1.11,1.09])
        if var=='T':eq(v[:2].round(3),[.045,.045])
    for nm,col,expected in [('04_F2_ET_series','product',[.88,.40,-.48]),('04_F3_regional_ET_series','product_or_center',[1.25,.28,-.97])]:
        d=read(nm)
        by=d[d.series_type=='product'].pivot(index='year',columns=col,values='ET_MJJAS_mm')
        assert set(by.columns)==set(trends.CORE5)
        c=d[d.series_type=='core5_summary'].sort_values('year')
        eq((by-by.mean()).median(axis=1),c.anomaly)
        result=fit(c,'anomaly')
        print(nm,result)
        eq(result.round(2),expected)
    with xr.open_dataset(B/'04_F3_ET_W2_maps.nc') as ds:
        eq(trends.masks(ds.tp_mask.astype(bool)),ds.central_mask)
    d=read('04_F4_SWD_Central_series')
    for var,g in d.groupby('variable'):
        f=g[g['product']=='TPMFD'] if var=='P' else g[g.series_type=='center']
        v=fit(f,'anomaly')
        print('F4',var,v)
        scale,places,expected={'P':(1,2,[1.70,.30,-1.40]),'SM':(1000,2,[1.23,-.24,-1.48]),
            'SWD':(1,2,[-.20,-.44]),'VPD':(1000,2,[-2.78,3.48,6.26]),
            'Wind':(1,3,[-.041,.011,.052])}[var]
        eq((v[:len(expected)]*scale).round(places),expected)
    for prefix,col,idx,reps,seed in [('04_F5_MFC','MFC_kg_m-2_s-1','region',1000,2026101505),('04_F6_boundary','transport_kg_s','macro_boundary',300,2026101506)]:
        d=read(prefix+'_series')
        estimates=read(prefix+'_trends')
        for k,g in d.groupby(idx):
            g=g.sort_values('year')
            for _,r in estimates[estimates['boundary' if 'boundary' in estimates else idx]==k].iterrows():
                got=fit(g,col,r.estimator)
                print(prefix,k,r.estimator,got)
                eq(got,[r.pre_slope,r.post_slope,r.delta_slope],1e-15)
                if r.estimator=='Theil-Sen':
                    ci=trends.bootstrap_delta(g.year,g[col],'W2','Theil-Sen',n_boot=reps,seed=seed)
                    print('95% interval',ci)
                    eq(ci,[r.uncertainty_low,r.uncertainty_high],1e-15)
    b=estimates[estimates.estimator=='OLS'].set_index('boundary').delta_slope
    eq(b.drop('Total').sum(),b.Total)
    eq((b.loc[['East','North','South','West','Total']]/1000).round(1),[-380.1,122.7,209.7,6.8,-40.9])
    q=read('04_F7_qvn_annual').sort_values('year')
    eq(q.actual_anomaly,q.dynamic+q.moisture_state+q.interaction,1e-14)
    t=read('04_F7_qvn_trends')
    for k,g in t.groupby('boundary'):
        v=g.set_index('component').delta_slope
        eq(v.actual_anomaly,v.dynamic+v.moisture_state+v.interaction,1e-14)
        if k=='East':
            for key in v.index:eq(fit(q,key)[2],v[key],1e-14)
            print('F7',v.to_dict())
    d=read('04_F8_bridge_series').sort_values('year')
    eq(d.East_dynamic,q.dynamic,1e-14)
    for k in ['U500_TP','East_dynamic']:
        eq(bridge.centered_nine_year(d[k]),d[k+'_standardized_centered_9yr'])
    r=pearsonr(d.U500_TP,d.East_dynamic).statistic
    print('F8',r,fit(d,'U500_TP'))
    eq(r,read('04_F8_full_record_association').pearson_r.iloc[0])
    eq(round(r,3),-.899)
    print('Regional checks complete.')
if __name__=='__main__':
    verify()
