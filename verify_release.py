#!/usr/bin/env python3
"""Verify archive integrity and recalculate saved paired endpoints, without a GPU."""
from pathlib import Path
from hashlib import sha256
from collections import Counter
import json,subprocess,sys,tempfile,zipfile,statistics

archive=Path(sys.argv[1] if len(sys.argv)>1 else 'rsi_reproduction_code_data.zip')
with tempfile.TemporaryDirectory(prefix='rsi-review-') as temporary:
    root=Path(temporary)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for name in z.namelist():
            p=Path(name)
            assert not p.is_absolute() and '..' not in p.parts
        z.extractall(root)
    manifest=json.loads((root/'MANIFEST.json').read_text())
    for r in manifest['files']:
        data=(root/r['path']).read_bytes()
        assert len(data)==r['size'] and sha256(data).hexdigest()==r['sha256'],r['path']
    index=[json.loads(s) for s in (root/'census-release/census/response-index.jsonl').read_text().splitlines()]
    assert len(index)==1227
    assert Counter(x['benchmark'] for x in index)=={'gsm8k':903,'math500':324}
    assert all(len(row['responses'])==5 for row in index)
    for group in ['qa','qb','ms16']:
        f=root/'recorded/closure_20261213/resume17/independent_math.py'
        p=subprocess.run([sys.executable,'-B',str(f),group,'--final'],text=True,capture_output=True)
        assert p.returncode==0,(group,p.stdout,p.stderr)
        print('Independent scalar check',p.stdout.strip())
    result=json.loads((root/'recorded/closure_20261213/heldout.json').read_text())
    for step in [16,64]:
        for method in ['adam','joint']:
            row=result['Qwen-'+str(step)][method]
            assert len(row['per_question'])==row['n']==12
            assert abs(statistics.mean(row['per_question'])-row['projected'])<1e-10
            print('Qwen',step,method,'hit',str(row['passed'])+'/12',
                  'match',str(row['equivalent'])+'/12','near',str(row['near'])+'/12',
                  'projection',format(row['projected'],'.4f'))
    print('Verified',len(manifest['files']),'files and 1,227 indexed response banks.')
