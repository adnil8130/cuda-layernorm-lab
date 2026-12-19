"""Validate and extract NCU reports. Usage: python read_profiles.py reports/<run>"""
import csv
import subprocess
import sys
from pathlib import Path

root=Path(sys.argv[1]).resolve()
cli='ncu.bat' if sys.platform=='win32' else 'ncu'
common={'ns':'gpu__time_duration.sum','read_B':'dram__bytes_read.sum','write_B':'dram__bytes_write.sum'}
extra={
    'ld_requests':'l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum',
    'ld_sectors':'l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum',
    'st_requests':'l1tex__t_requests_pipe_lsu_mem_global_op_st.sum',
    'st_sectors':'l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum',
    'SM_pct':'sm__throughput.avg.pct_of_peak_sustained_elapsed',
    'fadd_cycle':'smsp__sass_thread_inst_executed_op_fadd_pred_on.sum.per_cycle_elapsed',
    'fmul_cycle':'smsp__sass_thread_inst_executed_op_fmul_pred_on.sum.per_cycle_elapsed',
    'ffma_cycle':'smsp__sass_thread_inst_executed_op_ffma_pred_on.sum.per_cycle_elapsed',
    'grid':'launch__grid_size','block':'launch__block_size','waves':'launch__waves_per_multiprocessor',
    'regs':'launch__registers_per_thread','theory_pct':'sm__maximum_warps_per_active_cycle_pct',
    'occ_pct':'sm__warps_active.avg.pct_of_peak_sustained_active',
    'active':'smsp__warps_active.avg.per_cycle_active','eligible':'smsp__warps_eligible.avg.per_cycle_active',
    'issue_pct':'smsp__issue_active.avg.pct_of_peak_sustained_active',
    'long':'smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio',
    'barrier':'smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio',
    'dram_pct':'dram__cycles_active.avg.pct_of_peak_sustained_elapsed',
    'L2_hit_pct':'lts__t_sector_hit_rate.pct','L2_sectors':'lts__t_sectors.sum',
    'local_ld':'l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum',
    'local_st':'l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum',
    'bank_conflicts':'l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum'
}
labels=['GPU Speed Of Light Hierarchical Roofline Chart (Single Precision)',
        'L1 Roofline (Global/Local)','L2 Roofline','DRAM Roofline']
def read(file,*args):
    return subprocess.check_output([cli,'--import',str(file),*args]).decode(errors='replace')

for kind in ['range','graph','full']:
    if kind=='graph' and not list(root.glob('*-graph.ncu-rep')):
        continue
    result=[]
    for r,n in ((64,1024),(64,2048),(4096,1024)):
        for name in ('v1','v2','final','early'):
            file=root/f'{name}-{r}-x-{n}-{kind}.ncu-rep'
            if kind=='range' and not file.exists():
                file=root/f'{name}-{r}-x-{n}-app-range.ncu-rep'
            header,units,*rows=csv.reader(read(file,'--page','raw','--print-units','base','--csv').splitlines())
            assert units[header.index(common['ns'])]=='ns'
            expected=3 if kind=='full' and name=='v1' else 1
            assert len(rows)==expected, file
            if kind=='full':
                details=read(file,'--page','details','--section','SpeedOfLight_HierarchicalSingleRooflineChart','--print-details','all')
                assert all(details.count(label)>=expected for label in labels),file
            for row in rows:
                raw=dict(zip(header,row))
                data=dict(rows=r,width=n,path=name,kernel=raw['Kernel Name'].split('(')[0].split('<')[0])
                for field,key in {**common,**(extra if kind=='full' else {'L2_B':'lts__t_bytes.sum'})}.items():
                    data[field]=float(raw[key].replace(',',''))
                if kind!='full':
                    data['B_algo']=8*(r*n+r+n)
                    data['alpha_dram']=round((data['read_B']+data['write_B'])/data['B_algo'],4)
                    data['alpha_L2']=round(data['L2_B']/data['B_algo'],4)
                else:
                    data['roofline_verified']='L1/L2/DRAM'
                result.append(data)
    with (root/f'{kind}.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    print(f'{len(result)} {kind} rows checked')
