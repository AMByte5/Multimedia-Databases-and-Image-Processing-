"""Local HTTP smoke test for the packaged defense UI; no external services."""
import importlib.util
import json
import re
import sys
import threading
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'defense'))


def main():
    spec = importlib.util.spec_from_file_location('test_defense_app', ROOT / 'defense/app.py')
    app = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app)
    app.RESULTS = ROOT / 'generated/web-test'
    app.RESULTS.mkdir(parents=True, exist_ok=True)
    server = app.ThreadingHTTPServer(('127.0.0.1', 0), app.H)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f'http://127.0.0.1:{server.server_port}'
    examples = json.loads((ROOT / 'examples.json').read_text())
    try:
        for route in ['/attack', '/defense']:
            with urllib.request.urlopen(base + route) as response:
                assert response.status == 200
        for key, expected in [('original', 'Attack status unknown'), ('attacked', 'Attack target below threshold')]:
            boundary = 'local-submission-check'
            image = ROOT.parent / 'images' / examples[0]['images'][key]
            body = (f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="example.png"\r\n'
                    'Content-Type: image/png\r\n\r\n').encode() + image.read_bytes() + f'\r\n--{boundary}--\r\n'.encode()
            request = urllib.request.Request(base + '/defense/run', data=body,
                                            headers={'Content-Type': f'multipart/form-data; boundary={boundary}'})
            with urllib.request.urlopen(request) as response:
                html = response.read().decode()
                assert expected in html
            link = re.search(r'href="(/out/[^\"]+/report.json)"', html).group(1)
            with urllib.request.urlopen(base + link) as response:
                assert response.headers.get_content_type() == 'application/json'
                report = json.load(response)
                if key == 'original':
                    assert report['defense']['selected_defense'] == 'IdentityDefense'
                else:
                    assert report['pgd_evaluation']['target_removed_by_defense']
        print('Packaged HTTP UI, clean preservation, PGD defense and report download passed.')
    finally:
        server.shutdown()
        server.server_close()


if __name__ == '__main__':
    main()
