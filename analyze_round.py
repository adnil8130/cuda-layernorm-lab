"""Run with 'python analyze_round.py reports/<run>' after round_study."""
import csv
import math
import sqlite3
import statistics
import sys
from pathlib import Path
from collections import defaultdict

def write(path, fields, data):
    with path.open('w',newline='',encoding='utf-8') as f:
        out=csv.writer(f)
        out.writerow(fields.split())
        out.writerows(data)

def timing(src):
    groups=defaultdict(list)
    for row in csv.DictReader(src.open()):
        key=(int(row['rows']),int(row['width']),row['cache'],row['path'])
        groups[key].append((int(row['batch']),int(row['round']),float(row['us'])))
    expected={(b,i) for b in range(1,4) for i in range(1,302)}
    data=[]
    assert len(groups)==(27 if src.stem=='probe' else 54)
    for (r,n,c,p),obs in sorted(groups.items()):
        assert len(obs)==903 and {(b,i) for b,i,t in obs}==expected
        samples=sorted(t for _,_,t in obs)
        assert 0<samples[0] and math.isfinite(samples[-1])
        med=samples[451]
        p95=samples[math.ceil(.95*len(samples))-1]
        batches=[statistics.median(t for b,_,t in obs if b==i) for i in range(1,4)]
        size=8*r*n+(0 if p=='copy' else 8*(r+n))
        bw=size/med/1000
        data.append([r,n,c,p,len(samples),size,*[round(v,4) for v in (med,p95,*batches,bw,bw/608*100)]])
    write(src.with_name(src.stem+'-summary.csv'),
          'rows width cache path samples bytes p50_us p95_us b1_us b2_us b3_us GB_s pct_608',data)

def trace(src):
    db=sqlite3.connect(src.as_uri()+'?mode=ro',uri=True)
    kernels=db.execute('select value,streamId,start,end from CUPTI_ACTIVITY_KIND_KERNEL '
                       'join StringIds on shortName=id order by start').fetchall()
    data=[]
    assert len(kernels)==20 and len({k[1] for k in kernels})==1
    for i in range(5):
        group=kernels[4*i:4*i+4]
        assert [k[0] for k in group]==['evict','average_kernel','variant_kernel','output_kernel']
        e,a,b,c=group
        data.append([i+1,a[1],e[3]-e[2],a[3]-a[2],b[2]-a[3],b[3]-b[2],c[2]-b[3],c[3]-c[2],c[3]-a[2]])
    write(src.with_suffix('.csv'),'round stream eviction_ns A_ns gap_AB_ns B_ns gap_BC_ns C_ns span_ns',data)

root=Path(sys.argv[1]).resolve()
timing(root/'rounds.csv')
if (root/'probe.csv').exists(): timing(root/'probe.csv')
if (root/'trace-v1.sqlite').exists(): trace(root/'trace-v1.sqlite')
