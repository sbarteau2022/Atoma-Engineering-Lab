# PR-BASE-1 Amendment 2: mlx_lm.generate, both checkpoints, 8k/16k/32k, 1 warm-up + 5 measured. 15-minute limit per run.
import os, subprocess, time
b = os.path.expanduser('~/baselines'); out = f'{b}/results/amendment2/mlx-lm'
for q in ('8bit', '4bit'):
    for p in ('8k', '16k', '32k'):
        for i in range(6):
            f = f'{out}/Qwen3.5-0.8B-{q}_{p}_run{i}.txt'
            cmd = [f'{b}/mlx-lm/bin/mlx_lm.generate', '--model', os.path.expanduser(f'~/models/Qwen3.5-0.8B-{q}'), '--prompt', '-', '--ignore-chat-template', '--max-tokens', '256', '--temp', '0']
            t = time.time()
            try:
                r = subprocess.run(cmd, stdin=open(f'{b}/prompt_{p}.txt', 'rb'), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=900)
                txt = r.stdout.decode('utf-8', 'replace') + f'\nexit={r.returncode}\n'
            except subprocess.TimeoutExpired as e:
                txt = (e.stdout or b'').decode('utf-8', 'replace') + '\nTIMEOUT after 900 s, run stopped\n'
            open(f, 'w').write(txt)
            keep = ' | '.join(l for l in txt.splitlines() if l.startswith(('Prompt:', 'Generation:', 'Peak', 'exit', 'TIMEOUT')))
            sw = subprocess.run(['sysctl', '-n', 'vm.swapusage'], capture_output=True, text=True).stdout.strip()
            print(q, p, f'run{i}', f'{time.time()-t:.0f}s', keep, '| swap', sw, flush=True)
