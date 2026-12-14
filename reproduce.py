"""Fresh local run. Preserve previous logs by running in a separate clone."""
from pathlib import Path
import subprocess,sys,os
def run(*args):
    subprocess.run([sys.executable,*args],check=True)
if __name__=='__main__':
    if Path('review/short.csv').exists():
        raise SystemExit('Keep existing reviewer labels safe. Use a fresh clone for a new experiment.')
    run('fetch.py')
    run('more.py')
    run('corpus.py')
    run('-m','unittest','-v')
    if '--full' in sys.argv:
        run('benchmark.py')
        for name in ['none','short1','short2','long1','long2']:
            path=Path('results')/(name+'.jsonl')
            if path.exists():path.unlink()
        run('qa.py','none')
        run('qa.py','Rerank')
        run('score.py')
