import argparse
from pathlib import Path
import zipfile

p=argparse.ArgumentParser();p.add_argument('--results',type=Path,required=True);a=p.parse_args()
root=Path.cwd();results=a.results.resolve()
if not results.is_relative_to(root) or not (results/'completion.json').exists():raise ValueError('Expected completed results inside repository')
out=root/'deliverables'/(results.name+'_results.zip');out.parent.mkdir(exist_ok=True)
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
    for path in [root/'extension',root/'configs',root/'EXTENSION_PROTOCOL.md',root/'DATASETS.md',root/'README.md',root/'submissions',results]:
        files=path.rglob('*') if path.is_dir() else [path]
        for f in files:
            if f.is_file() and '__pycache__' not in f.parts:z.write(f,f.relative_to(root))
print(out)
