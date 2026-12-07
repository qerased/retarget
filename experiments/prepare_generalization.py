"""Download pinned public inputs; preserve the predeclared split and checksums."""
import argparse,hashlib,json,shutil,urllib.request
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('workspace');p.add_argument('--manifest',type=Path,default=Path(__file__).with_name('generalization_manifest.json'));args=p.parse_args();out=Path(args.workspace);out.mkdir(parents=True,exist_ok=True)
    manifest_path=args.manifest;manifest=json.loads(manifest_path.read_text())
    inputs=out/'inputs';inputs.mkdir(exist_ok=True)
    for entry in manifest['entries']:
        path=inputs/entry['file']
        data=path.read_bytes() if path.exists() else urllib.request.urlopen(entry['url'],timeout=60).read()
        if hashlib.sha256(data).hexdigest()!=entry['raw_sha256']: raise ValueError(f'Checksum mismatch: {path.name}')
        if not path.exists():path.write_bytes(data)
    destination=out/'manifest.json'
    if destination.exists() and destination.read_bytes()!=manifest_path.read_bytes():raise ValueError('Refusing to overwrite a different protocol')
    shutil.copyfile(manifest_path,destination)
    license_url=f"https://raw.githubusercontent.com/BandaiNamcoResearchInc/Bandai-Namco-Research-Motiondataset/{manifest['revision']}/dataset/Bandai-Namco-Research-Motiondataset-1/LICENSE"
    (out/'LICENSE').write_bytes(urllib.request.urlopen(license_url,timeout=60).read())
    print(f'Prepared {len(manifest["entries"])} pinned clips in {out}')

if __name__=='__main__':main()
