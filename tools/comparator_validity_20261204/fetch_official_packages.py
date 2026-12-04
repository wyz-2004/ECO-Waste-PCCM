"""Download checksum-verified public Python source packages into E only."""
from pathlib import Path
import hashlib,io,json,os,subprocess,tarfile,urllib.request,zipfile,sys
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent;TMP=ROOT/'tmp';TMP.mkdir(parents=True,exist_ok=True)
for key in ['TEMP','TMP','TMPDIR','XDG_CACHE_HOME','PIP_CACHE_DIR']:os.environ[key]=str(TMP)
def main():
    downloads=ROOT/'downloads';vendor=ROOT/'vendor';downloads.mkdir(exist_ok=True);vendor.mkdir(exist_ok=True);rows=[]
    for name,version in [('missingpy','0.2.0'),('fancyimpute','0.7.0'),('knnimpute','0.1.0')]:
        info=json.load(urllib.request.urlopen('https://pypi.org/pypi/'+name+'/'+version+'/json',timeout=30))
        entry=next((u for u in info['urls'] if u['filename'].endswith('.whl')),next((u for u in info['urls'] if u.get('packagetype')=='sdist'),info['urls'][0]));target=downloads/entry['filename']
        if target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest()==entry['digests']['sha256']:data=target.read_bytes()
        else:
            r=subprocess.run(['curl.exe','--fail','--location','--retry','3','--connect-timeout','20','--max-time','120','--output',str(target),entry['url']],capture_output=True)
            if r.returncode:raise RuntimeError(r.stderr.decode('utf-8',errors='replace'))
            data=target.read_bytes()
        digest=hashlib.sha256(data).hexdigest()
        if digest!=entry['digests']['sha256']:raise RuntimeError('PyPI artifact SHA differs')
        target=downloads/entry['filename'];target.write_bytes(data);members=[]
        if zipfile.is_zipfile(io.BytesIO(data)):
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                for name_in in z.namelist():
                    path=(vendor/name_in).resolve()
                    if not path.is_relative_to(vendor.resolve()):raise RuntimeError('Unsafe archive path')
                    if name_in.endswith('/'):continue
                    path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(z.read(name_in));members.append(name_in)
        else:
            with tarfile.open(fileobj=io.BytesIO(data)) as archive:
                for member in archive.getmembers():
                    if not member.isfile():continue
                    parts=Path(member.name).parts
                    if len(parts)<2:continue
                    path=(vendor/Path(*parts[1:])).resolve()
                    if not path.is_relative_to(vendor.resolve()):raise RuntimeError('Unsafe archive path')
                    path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(archive.extractfile(member).read());members.append(str(path.relative_to(vendor)))
        rows.append({'package':name,'version':version,'artifact':str(target),'url':entry['url'],'sha256':digest,'project_urls':info['info']['project_urls'],'extracted_members':len(members)})
    (ROOT/'download_manifest.json').write_text(json.dumps({'status':'official_PyPI_artifacts_verified','files':rows},indent=2)+'\n','utf-8');print(json.dumps(rows))
if __name__=='__main__':main()
