"""Rebuild primary analyses from the released grid. Optionally refresh upstream inputs."""
from pathlib import Path
import os, subprocess, sys
ROOT=Path(__file__).resolve().parent
os.environ['OPENBLAS_NUM_THREADS']='1'

def run(script,*args):
    print('Running',script,flush=True)
    subprocess.run([sys.executable,str(ROOT/script),*args],cwd=ROOT,check=True)

if __name__=='__main__':
    if '--refresh-source' in sys.argv or '--repository-votes' in sys.argv:
        opts=['--repository-votes'] if '--repository-votes' in sys.argv else []
        run('analysis/analysis.py',*opts)
        run('scripts/export.py')
    run('scripts/apply_breaks.py')
    run('build.py')
    run('scripts/session_metrics.py')
    for args in [[],['--common'],['--continuous'],['--raw']]:
        run('analysis/baseline.py',*args)
    for name in """paper session_tables checks exposures pmv_bands check_bands half_hour half_verify
        half_plots paired_subgroups sex_models check_sex figure6 render6 sex_period table5
        check_table5 eda_serial verify_eda overview""".split():
        run('analysis/'+name+'.py')
    run('analysis/diagnostics.py')
    run('analysis/eda_serial.py','--unsmoothed')
    run('analysis/ibi_check.py','data/raw/empatica_e4')
    run('scripts/primary_tables.py')
    run('scripts/check_release.py')
