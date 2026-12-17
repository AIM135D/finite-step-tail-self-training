"""Prepare a separate Linux replay directory from a frozen fit. No training on preparation."""
import argparse,ast,hashlib,json,shutil,sys
from pathlib import Path
root=Path(__file__).resolve().parent
jobs=dict(qa='qa_5dbe64b806',qb='qb_ac8ab121d4',ms16='ms16_06299117d4',plain='plain_620130d10b',
          joint='joint_87e3f54f95',precision='precision_74cbd7e951',transfer='transfer_a78c125f06')
def prepare(job,checkpoint,output):
    base='closure_20261213' if job in ('qa','qb','ms16','plain') else 'pilot_20261213'
    source=root/'recorded'/base/job/(jobs[job]+'.py')
    code=source.read_text()
    manifest=json.loads((root/'MANIFEST.json').read_bytes())
    digest=next(x['sha256'] for x in manifest['files'] if x['path']==source.relative_to(root).as_posix())
    if hashlib.sha256(source.read_bytes()).hexdigest()!=digest:raise ValueError('Source checksum failed')
    guard=next(s for s in code.splitlines() if 'wrong workspace' in s and 'require(p.parent' in s)
    code=code.replace(guard,"    require(p.parent==Path("+repr(str(output))+"),'wrong workspace')")
    at=code.rindex('if __name__')
    code=code[:at]+'cfg["model"]='+repr(str(checkpoint))+'\n'+code[at:]
    ast.parse(code)
    output.mkdir(parents=True,exist_ok=False)
    for k in ['bank','model']:
        shutil.copyfile(root/'code/controlled/legacy/d2'/(k+'.py'),output/(k+'.py'))
    shutil.copyfile(root/'code/controlled/linux_gpu/launch.py',output/'launch.py')
    (output/'fit.py').write_text(code)
    print(output/'fit.py')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('job',choices=list(jobs))
    p.add_argument('checkpoint',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    prepare(args.job,args.checkpoint.resolve(),args.output.resolve())
