#!/usr/bin/env python3
# SPDX-License-Identifier: ISC
"""Build helpers for Astra-R240-S64 from a clean, unmodified EB6 checkout."""
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys

PIN = 'ae8fbf14c9ceaa7ca14bc1754390ca6e33542b75'
TRIAL = 'Astra-R240-S64'
OUT = Path('build/audit')
BLOBS = {
    'kernels/ada_v122_kernels.cuh': 'ed40be919a96845e496fa7728d22964ac774f626',
    'kernels/scan_v122.cu': 'd0c7b608f790c46c0a80d6ebb870018bcdc19775',
    'kernels/ada_v100_kernels.cuh': '840b172b07720f23e1ef79e4fb026ed8c16a29fc',
    'kernels/scan_fallback38.cu': 'eeee710bcc48b97e7c76427f0cff6eebf729e4d6',
    'experiments/fp8/probe.cu': '36060939c5ddb6cade10acf58cc2606b9128b2fd',
}


def prepare(head):
    if not re.fullmatch('[0-9a-f]{40}', head):
        raise ValueError('Missing research commit')
    if subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip() != PIN:
        raise ValueError('Expected frozen EB6 checkout')
    subprocess.run(['git', 'diff', '--exit-code', 'HEAD'], check=True)
    for name, digest in BLOBS.items():
        b = Path(name).read_bytes()
        if hashlib.sha1(b'blob %d\0' % len(b) + b).hexdigest() != digest:
            raise ValueError('Unexpected source ' + name)
    subprocess.run([sys.executable, 'experiments/fp8/gen_scan_common32.py'], check=True)
    # Retain includes, CTRL319 lookup declaration, launch helpers, distribution
    # and telemetry. Omit the versioned arm selector and original benchmark.
    src = Path('kernels/scan_v122.cu').read_text(encoding='utf8')
    pre = src[:src.index('const void* scan_lookup_v122(')]
    pre += src[src.index('void v122_check_resource('):src.index('int v122_run_bench(')]
    pre += '#define S64_COMMIT "' + head + '"\n'
    Path('build/generated/astra_s64_control.cuh').write_bytes(pre.encode())
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'COMMIT.txt').write_text(f'research={head}\ncontrol={PIN}\n', encoding='ascii')


def audit():
    # Reuse the exact loop and branch accounting used for the baseline.
    spec = importlib.util.spec_from_file_location('audit_eb6', 'scripts/audit_v122_dll.py')
    api = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api)
    ptx = api.parse_ptxas(str(OUT/'trial.txt'))
    ptx.update(api.parse_ptxas(str(OUT/'reference.txt')))
    exe = Path('build') / (TRIAL + '.exe')
    blocks = api.parse_sass_blocks(api.run_cmd(['cuobjdump', '--dump-sass', str(exe)]))
    report = {}
    errors = []
    for label, marker in [('CTRL319', r'ada_scan32_v79.*Li319'),
                          ('EB6', r'v122_scan_db2ctaILi1ELi1ELi0ELb0ELb0E'),
                          ('S64', 'astra_s64_scan'), ('repair', 'astra_s64_repair'),
                          ('packA', 'astra_s64_packILi1600E'), ('packB', 'astra_s64_packILi10240E')]:
        matches = [fn for fn in blocks if re.search(marker, fn)]
        if len(matches) != 1 or matches[0] not in ptx:
            raise ValueError(f'Expected one linked {label} and matching compiler record, saw {matches}')
        fn, = matches
        lines = blocks[fn]
        asm = '\n'.join(lines)
        (OUT / (label + '.sass')).write_text(asm, encoding='utf8')
        vals = {**ptx[fn], **api.analyze_sass(lines)}
        report[label] = vals
        if not vals['regs'] or any(vals[k] for k in ('ldl','spill_ld','spill_st')):
            errors.append(label+' missing register record or local memory traffic')
        if label in ('S64', 'EB6'):
            vals['occ'] = api.sm89_max_blocks(vals['regs'], 49920 + vals['smem'])
            vals['imma'] = asm.count('IMMA.16832')
            vals['qmma'] = asm.count('QMMA.16832')
            vals['wide15360'] = len(re.findall(r'IMAD\.WIDE[^\n]*0x3c00,',asm))
            if vals['regs'] > 128 or vals['occ'] < 2 or vals['loop_kb'] >= 16:
                errors.append(label+' capacity limit')
            if vals['ldg_loop'] or vals['inner_call'] or vals['cg']:
                errors.append(label+' unexpected hot load/call/cache mode')
            if (vals['imma'], vals['qmma']) != (24,8):
                errors.append(label+' incorrect count for loop plus peeled tail')
            if (label=='EB6' and vals['wide15360']!=32) or (label=='S64' and vals['wide15360']):
                errors.append(label+' unexpected wide reconstruction')
        print(label, json.dumps(vals,sort_keys=True),flush=True)
    print('Hot instruction delta:',report['S64']['hot']-report['EB6']['hot'])
    (OUT/'audit.json').write_text(json.dumps(dict(kernels=report,errors=errors),indent=2),encoding='utf8')
    if errors:
        raise ValueError('; '.join(errors))


if __name__ == '__main__':
    if sys.argv[1:] == ['audit']:
        audit()
    elif len(sys.argv)==3 and sys.argv[1]=='prepare':
        prepare(sys.argv[2])
    else:
        raise SystemExit('Use prepare RESEARCH_SHA or audit in the pinned checkout')
