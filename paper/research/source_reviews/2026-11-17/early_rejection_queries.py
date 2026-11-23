"""Save the public queries used to check exact rejection/projection prior work."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
QUERIES = [
    ('early_rejection', 'all:"speculative decoding" AND (all:"early rejection" OR all:"lazy verification" OR all:"output projection")'),
    ('exact_head', 'all:"language model" AND (all:"exact softmax" OR all:"lazy softmax" OR all:"maximum inner product" OR all:"certified retrieval")'),
    ('sparse_verification', 'id:2512.21911 OR id:2403.10444 OR id:2602.01274 OR id:2601.15498'),
]

record = {'recorded_at_host_utc': datetime.now(timezone.utc).isoformat(),
          'scope': 'Finite metadata search; titles and abstracts cannot establish novelty or reproduce claims.',
          'sources': []}
ns = {'a': 'http://www.w3.org/2005/Atom'}
for index, (label, query) in enumerate(QUERIES):
    if index:
        time.sleep(3)
    url = 'https://export.arxiv.org/api/query?' + urllib.parse.urlencode({
        'search_query': query, 'max_results': 40, 'sortBy': 'relevance'})
    item = {'label': label, 'query': query, 'url': url}
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'ASI-systems-prior-work-review/1.0'})
        with urllib.request.urlopen(req, timeout=45) as response:
            data = response.read()
        path = HERE / (label + '_search.xml')
        path.write_bytes(data)
        root = ET.fromstring(data)
        entries = []
        for entry in root.findall('a:entry', ns):
            entries.append({'url': entry.findtext('a:id', namespaces=ns),
                            'title': ' '.join(entry.findtext('a:title', default='', namespaces=ns).split()),
                            'abstract': ' '.join(entry.findtext('a:summary', default='', namespaces=ns).split()),
                            'published': entry.findtext('a:published', namespaces=ns)})
        item.update(status='retrieved', file=path.name, sha256=hashlib.sha256(data).hexdigest(), entries=entries)
        print(label + ': ' + str(len(entries)) + ' entries', flush=True)
    except Exception as error:
        item.update(status='failed', error=repr(error))
        print(label + ': ' + repr(error), flush=True)
    record['sources'].append(item)
    (HERE / 'early_rejection_metadata.json').write_text(json.dumps(record, indent=2, ensure_ascii=False) + '\n')
