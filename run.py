"""Render all panels, regenerate Table S1 and check regional statistics."""
from pathlib import Path
import argparse
import os
import sys
import subprocess
import hashlib

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('build'))
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    output = args.out.resolve()
    if output.exists() and any(output.iterdir()):
        parser.error('Choose a new or empty output directory.')
    for line in (root/'data.sha256').read_text().splitlines():
        digest, rel = line.split('  ', 1)
        p = root/rel
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=digest:
            raise RuntimeError(f'Missing or changed archive input: {rel}')
    output.mkdir(exist_ok=True,parents=True)
    env = dict(os.environ, TPET_OUTPUT=str(output), MPLBACKEND='Agg',
               MPLCONFIGDIR=str(output/'.mpl'), PYTHONDONTWRITEBYTECODE='1')
    for key in ['verify', 'F1','F2','F3','F4','F5','F6','F7','F8','SI']:
        print('Running',key,flush=True)
        args = [sys.executable,'-B',str(root/'code'/(key+'.py'))]
        if key=='SI':
            args.append('--check')
        subprocess.run(args,env=env,check=True)
    print('Outputs:',output)
if __name__=='__main__':
    main()
