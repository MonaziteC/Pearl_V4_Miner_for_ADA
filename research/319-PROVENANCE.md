# 319 reference build provenance

The 319 reference configuration combines the FlatA + E32Lut Windows host with the QWake GPU payload. The two components were built separately on December 13, 2026.

| Component | Recorded source | CI evidence |
| --- | --- | --- |
| `Pearl-Ada.exe` | [`ac32eca4`](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/ac32eca461d330749272824c8699cc8a30e1dee1) | [Windows host build](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/actions/runs/49107363082/job/151058944242) |
| `fp8-payload.dll` | [`69018eca`](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/69018eca6944821c8fce4b2af1175189d7157994) | [SM89 payload build](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/actions/runs/49106012658/job/151054669825) |

The [commit comparison](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/compare/69018eca6944821c8fce4b2af1175189d7157994...ac32eca461d330749272824c8699cc8a30e1dee1) shows no changes to the GPU source or the payload build workflow between the two builds. The later host commit is therefore the reference **source tree**, not the original payload's build ID. The published CI logs record component checksums. The old CI uploads are no longer available; the original assembled ZIP and its loader have not been independently hash-matched to the logs. A new build should not be advertised as byte-identical or assigned a historic performance result without validation.

The [709 reconstruction](BASELINE.md) is a separate historical baseline. The later [319 transfer A/B run](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/actions/runs/50512222043) is also a separate comparison, not the original reference package.
