#!/usr/bin/env python3
"""Install missing official GitHub CLI / Git LFS binaries without sudo."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import re
import shutil
import tarfile
import urllib.request

def install(tool):
    if shutil.which(tool):
        print(f'{tool} is already installed.')
        return
    if platform.system() != 'Linux':
        raise SystemExit('This installer is for Athena/Linux.')
    arch = {'x86_64':'amd64','aarch64':'arm64','arm64':'arm64'}.get(platform.machine())
    if not arch:
        raise SystemExit('Unsupported CPU architecture: '+platform.machine())
    repo = 'cli/cli' if tool == 'gh' else 'git-lfs/git-lfs'
    req = urllib.request.Request('https://api.github.com/repos/'+repo+'/releases/latest',
                                 headers={'User-Agent':'eeg-course-publisher','Accept':'application/vnd.github+json'})
    with urllib.request.urlopen(req, timeout=45) as response:
        release = json.load(response)
    pattern = (rf'gh_[\d.]+_linux_{arch}\.tar\.gz' if tool == 'gh'
               else rf'git-lfs-linux-{arch}-v[\d.]+\.tar\.gz')
    assets = [a for a in release['assets'] if re.fullmatch(pattern,a['name'])]
    if len(assets) != 1:
        raise SystemExit('Cannot identify a unique official binary archive.')
    asset=assets[0]
    digest=asset.get('digest','')
    if not re.fullmatch(r'sha256:[a-fA-F0-9]{64}',digest):
        raise SystemExit('Official asset has no usable SHA-256 digest; installation stopped.')
    url=asset['browser_download_url']
    if not url.startswith('https://github.com/'+repo+'/releases/download/'):
        raise SystemExit('Unexpected download origin.')
    print(f'Downloading official {repo} {release["tag_name"]} for Linux/{arch}.')
    with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'eeg-course-publisher'}),timeout=90) as response:
        payload=response.read()
    if hashlib.sha256(payload).hexdigest()!=digest.split(':',1)[1].lower():
        raise SystemExit('Archive checksum mismatch; nothing installed.')
    with tarfile.open(fileobj=io.BytesIO(payload),mode='r:gz') as archive:
        candidates=[m for m in archive.getmembers() if m.isfile() and Path(m.name).name==tool
                    and (tool!='gh' or '/bin/' in m.name)]
        if len(candidates)!=1:
            raise SystemExit('Cannot identify a unique executable.')
        binary=archive.extractfile(candidates[0]).read()
    destination=Path.home()/'.local/bin'/tool
    destination.parent.mkdir(parents=True,exist_ok=True)
    temporary=destination.with_suffix('.eeg-new')
    temporary.write_bytes(binary)
    temporary.chmod(0o755)
    os.replace(temporary,destination)
    print('Installed '+str(destination))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tool',choices=['gh','git-lfs'])
    install(parser.parse_args().tool)
