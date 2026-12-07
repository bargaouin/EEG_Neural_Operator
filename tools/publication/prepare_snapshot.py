#!/usr/bin/env python3
"""Prepare a complete public snapshot of an Athena project without changing it."""
import argparse
import csv
from datetime import datetime,timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import zipfile

OMIT_DIRS={'.git','__pycache__','.pytest_cache','.mypy_cache','.ruff_cache','.cache',
           'node_modules','.ssh','.aws','.azure','.config','venv','env','eeg_publish_tools'}
OMIT_FILES={'.DS_Store','.netrc','.npmrc','.pypirc','credentials','credentials.json',
            'id_rsa','id_dsa','id_ecdsa','id_ed25519','hosts.yml','.git-credentials'}
TEXT_EXT={'.md','.txt','.tex','.bib','.json','.jsonl','.csv','.tsv','.yaml','.yml',
          '.toml','.ini','.cfg','.py','.sh','.sbatch','.log','.out','.err','.html','.js','.mjs'}
ID_PATTERNS=[re.compile(r'\bV\s*(?:number|ID)\s*[:=]?\s*(\d{7,9})\b',re.I),
             re.compile(r'\\(?:newcommand|renewcommand)\s*\{\\\w*VNumber\}\s*\{(\d{7,9})\}')]
SECRETS=[re.compile(r'-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----'),
         re.compile(r'\bgh[pousr]_[A-Za-z0-9]{30,}\b'),
         re.compile(r'\bgithub_pat_[A-Za-z0-9_]{35,}\b'),
         re.compile(r'\bAKIA[0-9A-Z]{16}\b'),
         re.compile(r'(?i)\b(?:api[_-]?key|access[_-]?token|client[_-]?secret)\s*[:=]\s*[\"\'](?:sk-[A-Za-z0-9_-]{20,}|[A-Za-z0-9_-]{40,})[\"\']')]
MAX_DOCUMENT=64*1024*1024

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda:f.read(1024*1024),b''):h.update(part)
    return h.hexdigest()

def ids_in(text):
    return {m.group(1) for pattern in ID_PATTERNS for m in pattern.finditer(text)}

def pdf_text(blob):
    import fitz
    with fitz.open(stream=blob,filetype='pdf') as d:
        if d.is_encrypted: raise ValueError('Encrypted PDF needs manual review before publication.')
        return '\n'.join(p.get_text() for p in d)

def inspect_blob(name,blob,ids,secret_hits,label,depth=0):
    ext=Path(name).suffix.lower()
    if ext=='.pdf':
        text=pdf_text(blob)
    elif ext=='.zip' and depth<4:
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            for entry in z.infolist():
                if entry.is_dir():continue
                suffix=Path(entry.filename).suffix.lower()
                if suffix in TEXT_EXT|{'.pdf','.zip'}:
                    if entry.file_size>MAX_DOCUMENT:
                        raise ValueError('Document in archive is too large to inspect: '+label+'!'+entry.filename)
                    inspect_blob(entry.filename,z.read(entry),ids,secret_hits,label+'!'+entry.filename,depth+1)
        return
    elif ext in TEXT_EXT or Path(name).name.upper().startswith(('LICENSE','README')):
        try:text=blob.decode('utf-8')
        except UnicodeDecodeError:return
    else:return
    ids.update(ids_in(text))
    if any(pattern.search(text) for pattern in SECRETS):secret_hits.append(label)

def sanitize_blob(name,blob,ids,counts,depth=0):
    ext=Path(name).suffix.lower()
    if ext=='.zip' and depth<4:
        changed=False
        out=io.BytesIO()
        with zipfile.ZipFile(io.BytesIO(blob)) as z,zipfile.ZipFile(out,'w') as w:
            for entry in z.infolist():
                data=z.read(entry)
                suffix=Path(entry.filename).suffix.lower()
                new=(sanitize_blob(entry.filename,data,ids,counts,depth+1)
                     if not entry.is_dir() and suffix in TEXT_EXT|{'.pdf','.zip'} else data)
                changed|=new!=data
                w.writestr(entry,new)
        return out.getvalue() if changed else blob
    if ext=='.pdf':
        import fitz
        d=fitz.open(stream=blob,filetype='pdf')
        changed=False
        for page in d:
            rectangles=[]
            for block in page.get_text('dict')['blocks']:
                for line in block.get('lines',[]):
                    text=''.join(s['text'] for s in line['spans'])
                    if ids_in(text):rectangles.append(fitz.Rect(line['bbox']))
            for value in ids:rectangles.extend(page.search_for(value))
            if rectangles:
                for rect in rectangles:page.add_redact_annot(rect,fill=(1,1,1))
                page.apply_redactions(images=0,graphics=0)
                counts['pdf_redaction_regions']+=len(rectangles);changed=True
        result=d.tobytes(garbage=4,deflate=True,clean=True) if changed else blob
        d.close()
        return result
    if ext in TEXT_EXT or Path(name).name.upper().startswith(('LICENSE','README')):
        try:text=blob.decode('utf-8')
        except UnicodeDecodeError:return blob
        for value in ids:
            text,n=re.subn(r'(?<!\d)'+re.escape(value)+r'(?!\d)','[student ID omitted]',text)
            counts['text_id_replacements']+=n
        return text.encode('utf-8')
    return blob

def archive_documents(path):
    """Read small document members without loading a large data archive."""
    with zipfile.ZipFile(path) as archive:
        for entry in archive.infolist():
            if not entry.is_dir() and Path(entry.filename).suffix.lower() in TEXT_EXT|{'.pdf','.zip'}:
                if entry.file_size>MAX_DOCUMENT:
                    raise ValueError('Archive document needs separate inspection: '+str(path)+'!'+entry.filename)
                yield entry.filename,archive.read(entry)

def sanitize_large_archive(path,ids,counts):
    replacements={}
    for name,old in archive_documents(path):
        new=sanitize_blob(name,old,ids,counts)
        if new!=old:replacements[name]=new
    if not replacements:return
    fd,tmp=tempfile.mkstemp(prefix='.eeg-public-',dir=path.parent);os.close(fd)
    try:
        with zipfile.ZipFile(path) as src,zipfile.ZipFile(tmp,'w') as dst:
            for entry in src.infolist():
                if entry.filename in replacements:dst.writestr(entry,replacements[entry.filename])
                else:
                    with src.open(entry) as read,dst.open(entry,'w') as write:
                        shutil.copyfileobj(read,write,1024*1024)
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)

def prepare(source,output,assets):
    source=source.resolve();output=output.resolve();assets=assets.resolve()
    if source==output or source in output.parents:raise ValueError('Output must be beside the source folder, not inside it.')
    if output.exists():raise ValueError('Snapshot already exists. Use --resume in the shell publisher to push that snapshot, or choose --output for a new one.')
    if not (source/'EEG_Operator_Diversification').is_dir():
        raise ValueError('Run from the eeg-response-bench root, which contains EEG_Operator_Diversification/.')
    excluded=[]
    def ignore(folder,names):
        omitted=[]
        for name in names:
            p=Path(folder)/name
            if (name in OMIT_DIRS or name in OMIT_FILES or name.startswith(('.venv','.env'))
                or (p.is_dir() and name in {'github_publish','.eeg-github-publisher'})):
                omitted.append(name);excluded.append(str(p.relative_to(source)))
            elif p.is_symlink() and p.resolve()==source:
                raise ValueError('Circular project symlink: '+str(p))
        return omitted
    print('Copying the Athena project to '+str(output),flush=True)
    shutil.copytree(source,output,ignore=ignore,symlinks=False)
    docs=output/'reports';docs.mkdir(exist_ok=True)
    for p in (assets/'reports').glob('*.pdf'):shutil.copy2(p,docs/p.name)
    shutil.copytree(assets/'manuscript',output/'manuscript',dirs_exist_ok=True)
    if (output/'README.md').is_file():
        saved=output/'docs/README_before_publication.md';saved.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(output/'README.md',saved)
    shutil.copy2(assets/'README.md',output/'README.md')
    tools=output/'tools/publication';tools.mkdir(parents=True,exist_ok=True)
    for name in ['prepare_snapshot.py','install_tools.py','publish_from_athena.sh']:
        shutil.copy2(assets/name,tools/name)
    (output/'.gitignore').write_text('# Runtime files; study data and logs remain tracked.\n.venv*/\nvenv/\n__pycache__/\n.pytest_cache/\n.mypy_cache/\n.ruff_cache/\n.cache/\nnode_modules/\n.env\n.env.*\n.DS_Store\n')
    # Scan document content, including report archives. Arrays and model binaries are preserved byte-for-byte.
    ids=set();secret_hits=[];documents=[];large_archives=[];large_texts=[]
    for p in output.rglob('*'):
        if not p.is_file():continue
        ext=p.suffix.lower()
        if ext in TEXT_EXT|{'.pdf','.zip'} or p.name.upper().startswith(('LICENSE','README')):
            if p.stat().st_size>MAX_DOCUMENT:
                if ext in {'.pdf','.zip'}:
                    if ext=='.zip':
                        large_archives.append(p)
                        for name,blob in archive_documents(p):
                            inspect_blob(name,blob,ids,secret_hits,str(p.relative_to(output))+'!'+name)
                    else:raise ValueError('Large PDF needs manual inspection: '+str(p.relative_to(output)))
                else:
                    large_texts.append(p)
                    with p.open(errors='replace') as f:
                        for line in f:
                            ids.update(ids_in(line))
                            if any(pattern.search(line) for pattern in SECRETS):
                                secret_hits.append(str(p.relative_to(output)));break
                continue
            documents.append(p)
            inspect_blob(p.name,p.read_bytes(),ids,secret_hits,str(p.relative_to(output)))
    if secret_hits:
        raise ValueError('Possible credentials found in these snapshot files; values were not printed: '+', '.join(secret_hits[:20]))
    counts={'text_id_replacements':0,'pdf_redaction_regions':0}
    for p in documents:
        old=p.read_bytes();new=sanitize_blob(p.name,old,ids,counts)
        if new!=old:p.write_bytes(new)
    for p in large_archives:sanitize_large_archive(p,ids,counts)
    for p in large_texts:
        if not ids:continue
        fd,tmp=tempfile.mkstemp(prefix='.eeg-public-',dir=p.parent);os.close(fd)
        changed=False
        with p.open(errors='replace') as src,open(tmp,'w') as dst:
            for line in src:
                new=line
                for value in ids:
                    new,n=re.subn(r'(?<!\d)'+re.escape(value)+r'(?!\d)','[student ID omitted]',new)
                    counts['text_id_replacements']+=n
                changed|=new!=line;dst.write(new)
        if changed:os.replace(tmp,p)
        else:os.unlink(tmp)
    # Verify the known identifiers were removed from all inspected documents.
    for p in documents:
        found=set();hits=[];inspect_blob(p.name,p.read_bytes(),found,hits,str(p.relative_to(output)))
        if found:raise ValueError('Student identifier remains in '+str(p.relative_to(output)))
    for p in large_archives:
        for name,blob in archive_documents(p):
            found=set();hits=[];inspect_blob(name,blob,found,hits,name)
            if found:raise ValueError('Student identifier remains in archive '+str(p.relative_to(output)))
    evidence=output/'evidence/publication';evidence.mkdir(parents=True,exist_ok=True)
    files=sorted(p for p in output.rglob('*') if p.is_file())
    missing=[n for n in ['EEG_Course_Report.pdf','EEG_Supplement.pdf'] if not (docs/n).is_file()]
    if missing:raise ValueError('Required reports are missing: '+', '.join(missing))
    large=[{'path':str(p.relative_to(output)),'bytes':p.stat().st_size} for p in files if p.stat().st_size>=40*1024*1024]
    oversized=[x for x in large if x['bytes']>2*1024**3]
    if oversized:raise ValueError('Files exceed the conservative 2 GiB LFS per-file limit; split these before publishing: '+', '.join(x['path'] for x in oversized))
    state={'prepared_at_utc':datetime.now(timezone.utc).isoformat(),'source_directory':str(source),
           'snapshot_directory':str(output),'files_before_inventory':len(files),
           'bytes_before_inventory':sum(p.stat().st_size for p in files),
           'lfs_files':large,'omitted_runtime_or_credential_paths':excluded,
           'student_id_sanitization':counts,'complete':True}
    (evidence/'SNAPSHOT.json').write_text(json.dumps(state,indent=2)+'\n')
    with (evidence/'FILE_INVENTORY.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['path','bytes','sha256'])
        for p in sorted(p for p in output.rglob('*') if p.is_file() and p!=evidence/'FILE_INVENTORY.csv'):
            w.writerow([str(p.relative_to(output)),p.stat().st_size,sha(p)])
    print(json.dumps({'snapshot':str(output),'files':len(files),'MiB':round(state['bytes_before_inventory']/1024**2,1),
                      'large_files_using_LFS':len(large),'student_id_sanitization':counts},indent=2),flush=True)
    return state

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--assets',type=Path,default=Path(__file__).resolve().parent)
    a=p.parse_args()
    try:prepare(a.source,a.output,a.assets)
    except Exception as e:raise SystemExit(str(e))
