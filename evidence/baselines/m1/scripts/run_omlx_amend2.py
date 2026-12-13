# PR-BASE-1 Amendment 2: oMLX /v1/completions, both checkpoints, 8k/16k/32k, 1 warm-up + 5 measured.
# Raw prompt, max_tokens 256, temperature 0, header X-oMLX-Cache-Store: off on every request. 15-minute limit per request.
import json, os, subprocess, time, urllib.request, urllib.error
b = os.path.expanduser('~/baselines'); out = f'{b}/results/amendment2/omlx'
key = open(f'{b}/omlx_api_key').read().strip()
for q in ('8bit', '4bit'):
    for p in ('8k', '16k', '32k'):
        prompt = open(f'{b}/prompt_{p}.txt', encoding='utf-8').read()
        for i in range(6):
            body = json.dumps({'model': f'Qwen3.5-0.8B-{q}', 'prompt': prompt, 'max_tokens': 256, 'temperature': 0, 'stream': False}).encode()
            req = urllib.request.Request('http://127.0.0.1:8000/v1/completions', data=body, headers={'Content-Type': 'application/json', 'Authorization': f'Bearer {key}', 'X-oMLX-Cache-Store': 'off'})
            t = time.time()
            try:
                raw = urllib.request.urlopen(req, timeout=900).read()
            except urllib.error.HTTPError as e:
                raw = json.dumps({'http_error': e.code, 'body': e.read().decode('utf-8', 'replace')}).encode()
            except Exception as e:
                raw = json.dumps({'error': repr(e)}).encode()
            open(f'{out}/Qwen3.5-0.8B-{q}_{p}_run{i}.json', 'wb').write(raw)
            d = json.loads(raw); u = d.get('usage') or {}
            fr = (d.get('choices') or [{}])[0].get('finish_reason')
            sw = subprocess.run(['sysctl', '-n', 'vm.swapusage'], capture_output=True, text=True).stdout.strip()
            print(q, p, f'run{i}', f'{time.time()-t:.0f}s', 'finish=', fr, json.dumps(u) if u else json.dumps(d)[:500], '| swap', sw, flush=True)
