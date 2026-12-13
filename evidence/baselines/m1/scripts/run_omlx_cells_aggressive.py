# Sends PR-BASE-1 cells to a local oMLX server via /v1/completions and saves each raw JSON response.
import json, os, sys, urllib.request
base = os.path.expanduser('~/baselines')
key = open(f'{base}/omlx_api_key').read().strip()
out = f'{base}/results/omlx/guard_aggressive'
for q in ('8bit', '4bit'):
    for p in ('1k', '4k'):
        prompt = open(f'{base}/prompt_{p}.txt', encoding='utf-8').read()
        for i in range(6):
            body = json.dumps({'model': f'Qwen3.5-0.8B-{q}', 'prompt': prompt, 'max_tokens': 256, 'temperature': 0, 'stream': False}).encode()
            req = urllib.request.Request('http://127.0.0.1:8000/v1/completions', data=body, headers={'Content-Type': 'application/json', 'Authorization': f'Bearer {key}'})
            name = f'{out}/Qwen3.5-0.8B-{q}_{p}_run{i}.json'
            try:
                raw = urllib.request.urlopen(req, timeout=600).read()
            except urllib.error.HTTPError as e:
                raw = json.dumps({'http_error': e.code, 'body': e.read().decode('utf-8', 'replace')}).encode()
            except Exception as e:
                raw = json.dumps({'error': repr(e)}).encode()
            open(name, 'wb').write(raw)
            d = json.loads(raw)
            u = d.get('usage') or {}
            fr = (d.get('choices') or [{}])[0].get('finish_reason')
            print(q, p, f'run{i}', 'finish=', fr, json.dumps(u) if u else json.dumps(d)[:400], flush=True)
