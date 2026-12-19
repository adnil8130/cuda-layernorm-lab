"""Resident replay calibration. Run from the repository root after building -Methods."""
from pathlib import Path
import csv, sys, subprocess, statistics

out=Path(sys.argv[1])
exe=Path("build/Release/method_benchmark.exe").resolve()
with (out/'graph-batches.csv').open('x',newline='') as f:
    writer=csv.writer(f)
    writer.writerow("rows width pair batch round path us".split())
    for r,n in [(64,1024),(64,2048),(4096,1024)]:
        for pair in ['same','early','copy']:
            for batch in range(1,4):
                samples=[[],[]]
                lines=subprocess.check_output([str(exe),str(r),str(n),pair],text=True).splitlines()
                for row in csv.DictReader(lines):
                    k=int(row['path'])
                    writer.writerow([r,n,pair,batch,row['round'],k,row['us']])
                    samples[k].append(float(row['us']))
                assert [len(v) for v in samples]==[11,11]
                a,b=map(statistics.median,samples)
                print(r,n,pair,batch,a,b,round(a/b,4))
