#!/usr/bin/env python3
"""Deterministic schema and rejection tests only, not a performance benchmark."""
import unittest
from analyze_v83_quant_settled import summarize,PER_PHASE
def log(fused_us=26000,vt=23000):
    out=[
        '[ADA_V82_ABBA] saved_ms=1.924671 selected=SCAN32_4x2_V82_B_LUT_TRANSPOSE all_tiles=32000 digest_exact=1 plain_hit_set_exact=1',
        '[ADA_HOST_ABBA] comparable=1 selected=ahead verify_tail_ok=1 original_official_samples=2',
        '[ADA_V83_Q_ABBA] seq=137 bytes=6553600 exact=1 A1=2.1 B1=1.9 B2=1.9 A2=2.1 saved_ms=0.2 eligible=1 include_old_d2d=1',
    ]
    start=4000000
    for i in range(4*PER_PHASE):
        p,k=divmod(i,PER_PHASE);fused=p in (1,2);seq=138+i;start+=fused_us if fused else 29400
        out+=[
        f'[ADA_V83_Q_WINDOW] seq={seq} phase={p} index={k} arm={"fused" if fused else "V82"} same_B_target=1 official_samples=2',
        f'[ADA_PIPELINE_GROUP] seq={seq} epoch=2 verify0_us=22100 verify1_us=22800',
        f'[ADA_GROUP] seq={seq} epoch=2 macs=67108864000',
        f'[ADA_PIPELINE_TIMELINE] seq={seq} epoch=2 credited=1 ahead=1 gpu_begin_us={start-49000} quant_done_us={start-47000} gpu_done_us={start-25000} verify_begin_us={start-24000} verify_done_us={start-24000+(vt if fused else 23000)} settle_done_us={start}',
    ]
    out.insert(-3,'[ADA_V83_Q_WINDOW_END] seq=269 groups=132 selected=V82 settled_receipt=external')
    return out
class Run(unittest.TestCase):
    def test_good(self):
        p,g,r,y,t=summarize(log())
        self.assertTrue(y and t and g>0 and r>2.5)
        self.assertEqual([i['us'] for i in p],[940800,832000,832000,940800])
    def test_faster_not_goal(self):
        self.assertFalse(summarize(log(fused_us=27500))[3])
    def test_bad_tail(self):
        self.assertFalse(summarize(log(vt=23500))[3])
    def test_gate_or_epoch_or_units_or_duplicates(self):
        for a,b in [
            ('bytes=6553600','bytes=6553599'),
            ('saved_ms=1.924671','saved_ms=1.800000'),
            ('seq=166 epoch=2','seq=166 epoch=3'),
            ('macs=67108864000','macs=2'),
            ('seq=166 phase=0','seq=165 phase=0'),
            ('same_B_target=1','same_B_target=0'),
        ]:
            lines=log()
            for i,l in enumerate(lines):
                if a in l:
                    lines[i]=l.replace(a,b);break
            with self.assertRaises(ValueError):summarize(lines)
        with self.assertRaises(ValueError):summarize(log()+['[ADA_V83_Q_WINDOW_INVALID] reason=test'])
    def test_missing_official(self):
        with self.assertRaises(ValueError):summarize([x for x in log() if '[ADA_PIPELINE_GROUP] seq=155 ' not in x])
    def test_duplicate_settle(self):
        data=log();data+=[next(x for x in data if '[ADA_PIPELINE_TIMELINE] seq=150 ' in x)]
        with self.assertRaises(ValueError):summarize(data)
if __name__=='__main__':unittest.main()
