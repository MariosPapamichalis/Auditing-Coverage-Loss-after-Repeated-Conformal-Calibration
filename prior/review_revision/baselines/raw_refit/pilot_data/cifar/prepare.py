"""Fetch the two original CIFAR-100 arrays and verify their hashes."""
import hashlib
import json
import urllib.request
from pathlib import Path

root=Path(__file__).resolve().parent
manifest=json.loads((root/'provenance.json').read_text())
for item in manifest['sources']:
    path=root/item['file']
    if not path.exists():
        url=item['url'].replace('/main/','/5392f6c71473055060be3044becdde1cbc18284d/')
        urllib.request.urlretrieve(url,path)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=item['sha256']:
        raise ValueError(f'Unexpected digest for {path.name}')
    print(path.name, 'verified')
