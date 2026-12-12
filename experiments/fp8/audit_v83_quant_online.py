#!/usr/bin/env python3
"""Real SM89 quant control + optional trial audit; no timing."""
from collections import Counter
import hashlib
from pathlib import Path
import re
import struct
import sys
from audit_v83_quant_probe import text_sections

def main(ref, test, log_path):
    a=text_sections(ref); b=text_sections(test)
    extra=set(b)-set(a)
    assert len(a)==6 and len(extra)==2 and set(a)|extra==set(b)
    assert a=={k:b[k] for k in a}
    log=Path(log_path).read_text(encoding='utf-8-sig')
    spec={'noise38_quant83':(40,2),'v83_quant_equal':(17,None)}
    for item in sorted(extra):
        short=next(s for s in spec if s in item)
        cap,stores=spec.pop(short)
        code,regs=b[item]
        matches=re.search(r'Function properties for '+re.escape(item[6:])+r'\s+(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads\s+ptxas info\s+: Used (\d+) registers',log)
        assert matches and tuple(map(int,matches.groups()))==(0,0,0,regs) and regs<=cap
        ops=Counter(x&4095 for x,y in struct.iter_unpack('<QQ',code))
        assert ops[0x983]==ops[0x387]==0 and (stores is None or ops[0x986]==stores)
        print(f'V83_QUANT_ONLINE_NATIVE kernel={short} regs={regs} spills=0 stack=0 local=0 text_sha256={hashlib.sha256(code).hexdigest()}')
    assert not spec
    print('V83_QUANT_ONLINE_NATIVE frozen_control_texts=6 byte_identical=1 PASS (not device timing)')
if __name__=='__main__':main(*sys.argv[1:])
