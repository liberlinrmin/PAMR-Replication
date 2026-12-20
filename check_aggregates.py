"""Reproduce Z3 paired estimates from ordered score-bin counts, without text or raw outputs.
The 384 rows retain 24 blocks of 16 pairs. Arrays are [pair, positive score in
descending order, (count, errors)]. Deferrals consume budget but are ineligible.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
import csv
from pathlib import Path
d=Path(__file__).resolve().parent/'tables'
def table(n):
    with (d/n).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
rng=np.random.default_rng(20261219)
def results(mode):
    f=np.zeros((10000,384),dtype='int16')
    if mode=='pair':
        for i in range(24):
            x=rng.integers(0,16,(10000,16))
            np.add.at(f,(np.arange(10000)[:,None],16*i+x),1)
    else:
        x=rng.integers(0,24,(10000,24))
        b=np.zeros((10000,24),dtype='int16')
        np.add.at(b,(np.arange(10000)[:,None],x),1)
        f=b.repeat(16,axis=1)
    assert np.all(f.sum(1)==384)
    f=np.vstack([np.ones(384),f])
    rates={}
    with np.load(d/'risk_counts.npz',allow_pickle=False) as archive:
        for k in archive.files:
            model,rule=k.split('__')
            mat=archive[k]
            assert mat.shape[0]==384 and mat.shape[2]==2
            remaining=np.full(len(f),10368.0)
            total=np.zeros(len(f))
            for j in range(mat.shape[1]):
                n,err=(f@mat[:,j,:]).T
                keep=np.minimum(remaining,n)
                total+=keep*err/np.maximum(n,1)
                remaining-=keep
            assert not np.any(remaining)
            rates[model,rule]=total*100/10368
    for rule in set(k[1] for k in rates):
        rates['mean',rule]=np.mean([rates[m,rule] for m in ['gemma','qwen','llama']],axis=0)
    return rates
records=table('intervals.csv')
assert len(records)==len({(r['resampling'],r['model'],r['contrast']) for r in records})==40
for mode in ['pair','block']:
    rates=results(mode)
    for row in records:
        if row['resampling']!=mode:continue
        model=row['model']
        a,b=row['contrast'].split('-')
        deltas=rates[model,a]-rates[model,b]
        estimates=[deltas[0],*np.sort(deltas[1:])[[249,9749]]]
        assert int(row['usable'])==10000
        np.testing.assert_allclose(estimates,[float(row[k]) for k in ['delta_pp','lo_pp','hi_pp']],atol=1e-9,rtol=0)
        if model=='mean':print(mode,row['contrast'],*[round(z,4) for z in estimates])
strata=table('vote_strata.csv')
for field in ['issued','selected','outside']:
    assert abs(sum(float(r[field]) for r in strata[:-1])-float(strata[-1][field]))<1e-7
assert abs(float(strata[-1]['selected'])+31104*(rates['mean','C17'][0]-rates['mean','max'][0])/100)<1e-7
print('PASS 40/40 paired contrasts plus vote-stratum totals. No private files used.')

