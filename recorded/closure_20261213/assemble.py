import sys, json, hashlib
from pathlib import Path
D=Path(__file__).resolve().parent
kind=sys.argv[1]
cfg=json.loads((D/(kind+'.json')).read_text())
module={'qa':'joint','qb':'joint','ms':'mistral'}.get(kind,kind)
raw=(D/'runtime.py').read_text()+'\n'+(D/(module+'_runner.py')).read_text()+'\ncfg=json.loads('+repr(json.dumps(cfg,ensure_ascii=True,separators=(',',':')))+')\nif __name__=="__main__":boot()\n'
compile(raw,'generated.py','exec')
sha=hashlib.sha256(raw.encode()).hexdigest()
file=D/kind/(kind+'_'+sha[:10]+'.py')
file.parent.mkdir(exist_ok=True)
if file.exists():assert file.read_text()==raw
else:file.write_text(raw)
print(file.name)
