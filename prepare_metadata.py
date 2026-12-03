"""Restore five frozen metadata files with path, length and SHA verification."""
from pathlib import Path
import argparse,hashlib,json,os,stat,zipfile
ROOT=Path(__file__).resolve().parent
EXPECTED=json.loads(r'''{"canonical_codec_document.json": {"bytes": 5292960, "sha256": "c4a6ef08ceaf4e9a912e30fba028952e41a6a71dc1dbe6acc93179529ec42582"}, "factor_table.csv": {"bytes": 7458472, "sha256": "26f82fa157311f6a6d1fc3c4e04a2a1d928ae211c90047636bfecc1b9512afac"}, "inventory_verification.json": {"bytes": 1436979, "sha256": "886cbd91b76c4618b243707ef36ea903e991c8de95d8f0e561f78c8afb9f4f92"}, "percent_cells.csv": {"bytes": 2505451, "sha256": "d35199245191d18cf6343fc5daaa4c358452e788faf56b104147eeb0dce5e1ed"}, "unit_metadata_manifest.json": {"bytes": 136414, "sha256": "e30438e809d797d355409303c070dc6d2b6d17d3508a18a7b9e92ed804e00a4c"}}''')
ARCHIVE_SHA256='1856b3c7c7eb6f880b6d754a5501d8f796efa9648e62b11416840224f64f55b6'
def sha_bytes(raw):return hashlib.sha256(raw).hexdigest()
def inspect_entries(z):
    rows=z.infolist();names=[r.filename for r in rows]
    if len(names)!=len(set(names)) or set(names)!=set(EXPECTED):raise ValueError('Archive must contain exactly the five frozen filenames')
    for r in rows:
        name=r.filename
        if r.is_dir() or Path(name).name!=name or '/' in name or '\\' in name or ':' in name or name in ['.','..'] or stat.S_ISLNK(r.external_attr>>16):raise ValueError('Unsafe archive member')
        if r.file_size!=EXPECTED[name]['bytes']:raise ValueError('Unexpected metadata length')
    return rows
def prepare(check_only=False):
    directory=ROOT/'metadata/units';archive=directory/'frozen_metadata.zip'
    if not directory.resolve().is_relative_to(ROOT.resolve()) or archive.is_symlink():raise ValueError('Metadata directory/archive escaped repository')
    if sha_bytes(archive.read_bytes())!=ARCHIVE_SHA256:raise ValueError('Frozen archive SHA differs')
    # Validate every complete member before writing any output.
    data={}
    with zipfile.ZipFile(archive) as z:
        for r in inspect_entries(z):
            with z.open(r) as handle:raw=handle.read(EXPECTED[r.filename]['bytes']+1)
            if len(raw)!=EXPECTED[r.filename]['bytes'] or sha_bytes(raw)!=EXPECTED[r.filename]['sha256']:raise ValueError('Metadata member SHA differs')
            data[r.filename]=raw
    for name in data:
        path=directory/name
        if path.is_symlink() or not path.resolve().is_relative_to(directory.resolve()):raise ValueError('Metadata path escaped directory')
        if path.exists() and (not path.is_file() or sha_bytes(path.read_bytes())!=EXPECTED[name]['sha256']):raise ValueError('Existing metadata differs; refusing overwrite: '+name)
    created=[]
    for name,raw in data.items():
        path=directory/name
        if check_only:
            if not path.is_file():raise ValueError('Metadata not prepared: '+name)
        elif not path.exists():
            temp=path.with_name(path.name+'.preparing')
            with temp.open('xb') as handle:handle.write(raw)
            # All filenames are fixed. Do not replace a concurrently created file.
            if path.exists():temp.unlink();raise RuntimeError('Metadata appeared concurrently; rerun validation')
            os.replace(temp,path);created.append(name)
        if sha_bytes(path.read_bytes())!=EXPECTED[name]['sha256']:raise ValueError('Metadata output SHA differs')
    return {'status':'passed','files_verified':len(data),'created':created,'archive_sha256':ARCHIVE_SHA256,'uncompressed_bytes':sum(len(x) for x in data.values()),'model_fits':0}
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--check',action='store_true');a=p.parse_args()
    print(json.dumps(prepare(a.check),indent=2))
if __name__=='__main__':main()
