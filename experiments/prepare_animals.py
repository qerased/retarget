"""Fetch only three pinned/checksummed research samples for the animal pilot.

Data remain subject to source terms. This script does not download the full
MoCapAnything corpus or redistribute its Truebones-derived assets.
"""
import argparse,hashlib,io,json,urllib.request,zipfile
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('workspace');a=p.parse_args();out=Path(a.workspace);inputs=out/'inputs';inputs.mkdir(parents=True,exist_ok=True)
 manifest_path=Path(__file__).with_name('animal_manifest.json');raw_manifest=manifest_path.read_bytes();m=json.loads(raw_manifest)
 dest=out/'manifest.json'
 if dest.exists() and dest.read_bytes()!=raw_manifest:raise ValueError('Refusing to overwrite a different manifest')
 for name,entry in m['inputs'].items():
  if Path(name).name!=name:raise ValueError('Input names must be plain filenames')
  path=inputs/name
  if path.exists():data=path.read_bytes()
  else:
   data=urllib.request.urlopen(entry['url'],timeout=60).read()
   if 'member' in entry:
    if hashlib.sha256(data).hexdigest()!=entry['archive_sha256']:raise ValueError('Archive checksum mismatch')
    data=zipfile.ZipFile(io.BytesIO(data)).read(entry['member'])
  if hashlib.sha256(data).hexdigest()!=entry['sha256']:raise ValueError(f'Checksum mismatch: {name}')
  if not path.exists():path.write_bytes(data)
 dest.write_bytes(raw_manifest)
 print('Prepared 3 samples. See manifest license_note and ANIMALS.md for source terms.')

if __name__=='__main__':main()
