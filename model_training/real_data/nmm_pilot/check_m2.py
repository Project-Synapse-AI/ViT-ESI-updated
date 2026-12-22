"""Read-only progress and verification for the approved December M2 jobs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import json
import subprocess
import tarfile
from urllib.parse import quote
from urllib.request import Request, urlopen

PROJECT = 'fyp-eeg-inverse'
BUCKET = 'fyp-eeg-inverse-nmm-pilot-20261214-662017213148'
JOBS = {'a': [90, 180, 270, 360], 'b': [450, 541, 631, 721], 'c': [811, 901, 992]}
ROOT = Path(__file__).resolve().parents[2] / 'results'


def check(shard):
    job = 'nmm-m2-20261223-' + shard
    status = json.loads(get(f'https://batch.googleapis.com/v1/projects/{PROJECT}/locations/us-central1/jobs/{job}'))['status']
    prefix = job + '/results/'
    base = f'https://storage.googleapis.com/storage/v1/b/{BUCKET}/o'
    listing = json.loads(get(base + '?fields=nextPageToken,items(name,size)&prefix=' + quote(prefix)))
    if listing.get('nextPageToken'):
        raise ValueError('Unexpectedly large result listing')
    objects = {o['name'][len(prefix):]: int(o['size']) for o in listing.get('items', [])}

    def read(name):
        return get(base + '/' + quote(prefix + name, safe='') + '?alt=media')

    stage = read('stage.txt').decode().strip() if objects.get('stage.txt') else '-'
    manifests = sorted(k for k in objects if k.endswith('/complete.json'))
    print(job, status['state'], status.get('runDuration'), stage, len(manifests), 'manifests',
          sum(objects.values()), 'bytes', flush=True)
    if status['state'] == 'FAILED':
        print(status['statusEvents'][-1])
        if 'pilot.log' in objects:
            print(read('pilot.log').decode(errors='replace')[-900:])
    if not args.verify or status['state'] != 'SUCCEEDED':
        return
    expected = {f'checkpoints/a{n}/{kind}/complete.json' for n in JOBS[shard]
                for kind in ('condition-0', 'condition-1', 'condition-2', 'library')}
    assert set(manifests) == expected
    dest = ROOT / job / 'verified'
    dest.mkdir(exist_ok=True, parents=True)
    for name in ['results.sha256', 'summary.json', 'environment.json', 'exit-code.txt', 'pilot.log', *manifests]:
        path = dest / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(read(name))
    assert (dest / 'exit-code.txt').read_text().strip() == '0'
    digest = (dest / 'results.sha256').read_text().strip()
    archive = dest / 'results.tar.gz'
    if not archive.exists() or sha256(archive.read_bytes()).hexdigest() != digest:
        assert 0 < objects['results.tar.gz'] < 250_000_000
        blob = read('results.tar.gz')
        assert sha256(blob).hexdigest() == digest
        archive.write_bytes(blob)
    report = json.loads((dest / 'summary.json').read_bytes())
    assert sorted(r['region'] for r in report['records']) == JOBS[shard]
    with tarfile.open(archive) as tar:
        hashes = {sha256(tar.extractfile(m).read()).hexdigest() for m in tar if m.isfile()}
    for name in manifests:
        manifest = json.loads((dest / name).read_bytes())
        files = manifest['files']
        assert manifest['seed'] == 809164922
        if '/library/' not in name:
            assert len(files) == 10
        for f in files:
            assert objects[name.removesuffix('complete.json') + f['file']] == f['bytes']
            if '/library/' in name:
                assert f['sha256'] in hashes
    for r in report['records']:
        assert r['sampling_rate_hz'] == 500 and r['seed'] == 809164922
        assert all(c['sha256'] in hashes for c in r['clips'])
    print(job, digest, [(r['region'],len(r['clips']),round(r['total_seconds'])) for r in report['records']])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    token = subprocess.check_output(['gcloud.cmd', 'auth', 'print-access-token', '--project=' + PROJECT], text=True).strip()

    def get(url):
        with urlopen(Request(url, headers={'Authorization': 'Bearer ' + token}), timeout=90) as response:
            return response.read()

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(check, JOBS))

