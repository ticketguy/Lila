"""Archive primary method pages; do not execute code or endorse their claims."""
from datetime import datetime, timezone
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import urllib.request

HERE = Path(__file__).resolve().parent
SOURCES = [('sparse_verification', '2512.21911v1'),
           ('block_verification', '2403.10444v3'),
           ('learned_screening', '1810.12406v1')]


class Text(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []
        self.suppressed = 0

    def handle_starttag(self, tag, attrs):
        if tag in ('script', 'style'):
            self.suppressed += 1
        if tag in ('p', 'section', 'h1', 'h2', 'h3', 'table', 'li'):
            self.parts.append('\n')

    def handle_endtag(self, tag):
        if tag in ('script', 'style'):
            self.suppressed -= 1

    def handle_data(self, text):
        if not self.suppressed:
            self.parts.append(text)


record = {'recorded_at_host_utc': datetime.now(timezone.utc).isoformat(),
          'scope': 'Primary-source method review; no published speedup reproduced here.', 'sources': []}
for label, version in SOURCES:
    url = 'https://arxiv.org/html/' + version
    item = {'label': label, 'version': version, 'url': url}
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'ASI-systems-prior-work-review/1.0'})
        with urllib.request.urlopen(req, timeout=45) as response:
            data = response.read()
        page = HERE / (label + '_methods.html')
        page.write_bytes(data)
        parser = Text()
        parser.feed(data.decode('utf-8', errors='replace'))
        text = HERE / (label + '_methods.txt')
        text.write_text(''.join(parser.parts))
        item.update(status='retrieved', html=page.name, sha256=hashlib.sha256(data).hexdigest(), text=text.name)
        print(label + ': retrieved ' + str(len(data)) + ' bytes', flush=True)
    except Exception as error:
        item.update(status='failed', error=repr(error))
        print(label + ': ' + repr(error), flush=True)
    record['sources'].append(item)
    (HERE / 'exact_rejection_methods.json').write_text(json.dumps(record, indent=2) + '\n')
