"""Writes a checkpoint's policy as JSON the page can run:  python export.py runs/main/latest.pt ../trained/league.json [name]"""
import base64, json, sys, torch
ck = torch.load(sys.argv[1], map_location='cpu', weights_only=False); sd = ck['net']; out = {}
ren = {'gru.weight_ih': 'gru_ih.weight', 'gru.bias_ih': 'gru_ih.bias', 'gru.weight_hh': 'gru_hh.weight', 'gru.bias_hh': 'gru_hh.bias'}
skip = {'aimed', 'powered', 'gated', 'is_leg', 'is_gyro'}
for k, v in sd.items():
    if k in skip or k.startswith('priv_in.') or k.startswith('value.'): continue
    out[ren.get(k, k)] = dict(shape=list(v.shape), b64=base64.b64encode(v.float().numpy().tobytes()).decode())
cfg = dict(ck['cfg']); name = sys.argv[3] if len(sys.argv) > 3 else 'League'
json.dump(dict(name=name, cfg=cfg, update=ck['state']['update'], frames=ck['state']['frames'], tensors=out), open(sys.argv[2], 'w'))
print('wrote', sys.argv[2], sum(v.numel() for k, v in sd.items() if k not in skip and not k.startswith('priv_in.') and not k.startswith('value.')), 'actor weights from update', ck['state']['update'])
