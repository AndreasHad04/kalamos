"""Fetches the test pages.

python exam/get.py PACK [SCROLL ...]

PACK      the folder they go to, 5.3 GB for all of them
SCROLL    PHerc1447, PHerc0306B ... to take only these

Every zip is checked by its sha256, unpacked and removed. What is there already is not fetched again.
"""
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from kalamos.weights import LIST, fetch

if len(sys.argv) < 2:
    sys.exit(__doc__)
pack, only = Path(sys.argv[1]), sys.argv[2:]
files = json.loads((Path(__file__).parent / 'pages.json').read_text())
unknown = [s for s in only if not any(q['scroll'] == s for q in files.values())]
if unknown:
    sys.exit(f'no pages of {", ".join(unknown)}, there are {", ".join(sorted({q["scroll"] for q in files.values()}))}')
for name, q in files.items():
    if (only and q['scroll'] not in only) or all((pack / 'pages' / f'{n}.npz').exists() for n in q['pages']):
        continue
    f = fetch(name, q['sha256'], pack, LIST['address'])[0]
    with zipfile.ZipFile(f) as z:
        z.extractall(pack)
    f.unlink()
    print(f'{q["scroll"]}: {len(q["pages"])} pages in {pack}')
