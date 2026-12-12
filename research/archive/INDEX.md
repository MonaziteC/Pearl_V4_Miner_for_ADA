# 2026-12-13 迁移前的分支快照

每行对应同名标签 archive/2026-12-13/ 加原分支名。共 115 项，包含整理前的 main。原始清单见 [heads.tsv](heads.tsv)。标题来自 Git 提交，不能证明构建或实测通过。

只读查看旧版可用 `git fetch origin --tags` 后执行 `git worktree add --detach ../old-qf refs/tags/archive/2026-12-13/ada-r240-qearly-f-dll-win1`。如确需复原已删除分支，运行 `python scripts/archive.py --restore 原分支名`，只创建不存在的同名分支，不会覆盖任何分支。

草稿 PR [#2](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/pull/2) 的源、目标分支另行保留。

| 原分支 | 提交 | 标题 |
|---|---|---|
| `ada-1498-win1` | [cbd2708d6](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/cbd2708d69af02699b6536c7d39a12efb2a23f56) | Build the reviewed Ada 1498-instruction Windows DLL |
| `ada-1498-win2` | [3327d34bd](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/3327d34bdf564bf2a842f508bd2198230b39bbbd) | Build strict Ada 1498 with locally recreated checks |
| `ada-b96-fixed-host-win1` | [d7922b3ef](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/d7922b3efb6999f99772f8e0c3a41117fcc9cb30) | Build isolated B96 Windows host from fixed V92 |
| `ada-b96-fixed-host-win2` | [c73d102d8](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/c73d102d85a581131b98e926d9359e499dc2563c) | Verify B96 Windows host by source and runtime identity |
| `ada-b96-windows-dll1` | [aaf131621](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/aaf1316218e112694163fe0d917e754fdfe9dd54) | Build independent B96 Windows DLL against fixed V82 |
| `ada-breuse-dll-win1` | [287382971](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/28738297103f5e18f07e18e50504d2b0f5ad7e90) | Build the isolated Ada B reuse diagnostic DLL |
| `ada-fusedz0-1062-win1` | [948d1c3e8](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/948d1c3e819796cbdb3bc92a90229ae5bcfd86e1) | Build reviewed FusedZ0 1062 Windows DLL |
| `ada-fusedz0-win1` | [f9ab16ce8](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/f9ab16ce8ee6bb4e8b130b48f5b214ec6ff6b526) | Build and seal reviewed FusedZ0 1139 Windows DLL |
| `ada-online-pipeline-test-ci` | [7a75705d7](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/7a75705d7e2f9d3ca44e8e61766ebaa84983ff94) | CI: one Windows Rust build of frozen Ada online pipeline test |
| `ada-online-v1` | [05b3668d2](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/05b3668d20fce61922f3c7459d5052fa05a13a76) | Add Windows Ada online V4 miner on validated MODE18 |
| `ada-online-v1-ui` | [cc34b77a9](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/cc34b77a9e154c1d44bab64d23879c7edca8c8b5) | Show the Ada console summary every second |
| `ada-r240-1010-win1` | [66a8fce7a](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/66a8fce7aea246f613800616c183f46ac33cd2a6) | Build reviewed R240 1010 Windows DLL |
| `ada-r240-709-dll-win1` | [3c88de8a9](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/3c88de8a9569495e5939b16f7517d91932f35f01) | Extend 709 CI checkout depth for sealed source ancestry |
| `ada-r240-709-host-win1` | [b62597edd](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/b62597edd335ac01baeff8b4a57430e9c6000b19) | Build audited R240 709 Fold13 Windows EXE with defaults and drain |
| `ada-r240-755-ab4-win1` | [96a7764bc](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/96a7764bcc5950ffdd4ca6eddee5a45175a237d8) | Build reviewed Ada 755 signed replay Windows DLL |
| `ada-r240-763-ab4-win1` | [8acc5874f](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/8acc5874f5c47d80dcc471d37d9bf7ce5dc1d757) | Build and audit the reviewed R240 763 AB4 Windows DLL |
| `ada-r240-763-c08-win1` | [8327296e6](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/8327296e60aa8134e738a57b3d87caf36ae93373) | Build 763 C08 with unchanged GPU kernels and production ABI |
| `ada-r240-798-uv-win1` | [54b277d4a](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/54b277d4a91b806eff11f1a3aa694d6ccf4cfb98) | Build and audit 798 UV Windows DLL independently of BPFX |
| `ada-r240-838-win1` | [75153e70a](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/75153e70a0820f27f5b55a90c39055ad1841d2a4) | Build reviewed Ada R240 838 Windows DLL |
| `ada-r240-838-win2` | [94d490ab5](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/94d490ab52bc6899826293748d41214cff813d1c) | Build Ada R240 838 with complete pinned ancestry |
| `ada-r240-bpfx1-win1` | [2b450fccb](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/2b450fccb3038ea2dfa3f322243cdc7525bc9655) | Build BPFX1 cold B prefix DLL with unchanged 763 scan |
| `ada-r240-jfs-dll-win1` | [448252f9f](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/448252f9f75e42126248ce11a9dcea0824d7b08e) | Move the checked JFS capacity assertion to noncapturing function scope |
| `ada-r240-jfs-host-win1` | [2d39edd90](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/2d39edd90fab1e8879944cfc1ad57b8a8f442f53) | Build reviewed JFS Windows host with exact A preparation |
| `ada-r240-k2-fold13-dll-win1` | [76752d432](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/76752d43200a42011bddcec9f30bcead45b1defb) | Build audited R240 K2 Fold13 Windows DLL and SM89 audit |
| `ada-r240-k2-fold13-host-win1` | [e9b53e754](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/e9b53e75468566dede8317115695fcdcecd38a5c) | Build audited R240 K2 Fold13 Windows EXE |
| `ada-r240-qearly-f-dll-win1` | [f1f6352dd](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/f1f6352dde002ec4ad6d4c51c50011fb96e6dbdc) | Build audited QEarly F Windows DLL and SM89 audit |
| `ada-r240-qearly-f-host-win1` | [28869bcd1](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/28869bcd1f99e63b62404a237b0b2d6d362140d6) | Build audited QEarly F Windows EXE with compact production logs |
| `ada-v62-dll-once` | [4939406db](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/4939406db1d3df58f93a0ea8eae7d061ec3cd043) | CI V62: verify Ada I2FP unsigned round-to-zero in the linked DLL |
| `ada-v64-pipeline-win-once` | [fee3bf483](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/fee3bf483312c148747e38e190e45941237d24f8) | CI: verify and package the already built Ada V64 artifacts without rebuilding |
| `ada-v65-pipeline-win-once` | [0cf980862](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/0cf98086204186d194c964837caac0b1d1ae1165) | CI: build isolated Ada V65 Windows SM89 DLL and diagnostic EXE from exact pinned tree |
| `ada-v66-dll-win-once` | [717798cca](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/717798cca439b0264577aa692fc865e2844b034e) | CI: one isolated V66 Windows payload and native audit; no client rebuild |
| `ada-v67-host-win-once` | [3eb6d6041](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/3eb6d6041fa18cbd4345435230be4ec83031e305) | CI: one V67 Windows host-only Windows build; frozen V66 payload |
| `ada-v68-dll-win-once` | [a700e215e](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/a700e215ef2729b460ede84db5c16289ee328a7b) | Build frozen Ada V68 Windows SM89 DLL and final SASS audit once |
| `ada-v69-dll-win-once` | [771e9085e](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/771e9085e466555cb67f840473cc8ac51f7c9a73) | Build the frozen Ada V69 Windows SM89 DLL and final SASS audit once |
| `ada-v70-dll-win-once` | [8a4e71e11](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/8a4e71e1153d6bc8fa18b75dc3a3ccd2685d44b0) | Build reviewed Ada V70 Windows DLL and final matrix audit |
| `ada-v71-dll-win-once` | [dab72059e](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/dab72059eb1714dad3e17aef3d77042c4c3a54ba) | Build Ada V71 Windows DLL with exact Carry and native audit |
| `ada-v72-dll-win-once` | [2abdf5cdb](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/2abdf5cdb5157ce9166ac702d3a153f647148606) | Build Ada V72 Windows DLL with packed Replay threshold and final native audit |
| `ada-v73-dll-win-once` | [f99660f89](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/f99660f896f7694c9e077cc330501d571cd77a0b) | Build Ada V73 Windows DLL and tagged BF16 Anchor audit |
| `ada-v74-dll-win-once` | [dfb25689e](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/dfb25689efc4538279bb5c8dc1c48384c651a854) | CI: build the exact Ada V74 Windows SM89 DLL only |
| `ada-v75-dll-win-audit2` | [d5938f025](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/d5938f025992863ae70f7ba4d3d12217a0695c21) | CI: show exact Ada V75 native audit diagnostics, preserving gates |
| `ada-v75-dll-win-audit3` | [42ae3d2f3](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/42ae3d2f313fdb212ef0a194f18095c01d2495c4) | CI: build Ada V75 with exact cross-platform audit symbol recognition |
| `ada-v75-dll-win-once` | [fa403a1bb](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/fa403a1bb319817792a77714cf5b39a6cda1a664) | CI: build the exact Ada V75 Windows SM89 DLL only |
| `ada-v76-dll-win` | [1e5733c36](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/1e5733c3670a9ed8fb4232d19fbf7bf13d975432) | CI: build reviewed Ada V76 SM89 Windows DLL |
| `ada-v77-dll-win` | [4ff7b9cfa](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/4ff7b9cfa54a0cf06f2c272f7b11d8d83af06de0) | Build Ada V77 SM89 Windows DLL |
| `ada-v78-dll-win` | [fc5725bf2](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/fc5725bf22ad750fb99e90a97e3f055b7ca7e2fb) | Build Ada V78 Windows diagnostic DLL |
| `ada-v79-dll-win` | [e4e7f33b1](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/e4e7f33b1eae1d0e3b94913979cbdda8b2431f8b) | Build Ada V79 Windows combined DLL |
| `ada-v79-dll-win2` | [bb1dc6192](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/bb1dc6192f6eed97a0714152f0ac838575ac703a) | Build Ada V79 with explicit CUDA control block on Windows |
| `ada-v80-dll-win1` | [c52c8d615](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/c52c8d6153236337adbc983fe554553661dc6e05) | Build Ada V80 Windows DLL and SM89 audit |
| `ada-v80-dll-win2` | [4f96aaa91](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/4f96aaa919c0de0db99b20136202d2ec868a5d12) | Seal V80 Windows DLL without linker sidecars |
| `ada-v81-dll-win1` | [285b996b8](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/285b996b8609bd12a7f419dd443b91613d994c6b) | Build Ada V81 Windows DLL and SM89 audit |
| `ada-v82-common-grid-trial-win1` | [b9cf89005](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/b9cf8900562d1cf7a32bf01a3b671f7123fef371) | Fetch the full immutable source provenance chain before building |
| `ada-v82-dll-win1` | [015c6e924](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/015c6e924ff9d10b297b7368bf8d25f7cbf1eca1) | Build and audit Ada V82 Windows SM89 DLL |
| `ada-v82-pure-dll-win1` | [ebdf9bc3a](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/ebdf9bc3a4fad74a840e9351afd12b7bc6dda082) | Build Windows V82-only blocking payload without runtime performance selection |
| `ada-v82-pure-dll-win2` | [ae9020c98](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/ae9020c98484216da6fa5a77b502bf99a643d16b) | Verify fixed V82 DLL using actual CUDA section names and pinned image digests |
| `ada-v82-rtz-dll-win1` | [4797aaf27](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/4797aaf27b38482c9b946bfe804443464f35bb4a) | Build standalone exact V82 RTZ Windows DLL with independent untimed admission |
| `ada-v82-rtz-earlyq-win1` | [33d12c361](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/33d12c361a87c135653ff83821697b59242c4047) | Build isolated Astra5 Early-Q DLL on sealed RTZ |
| `ada-v82-rtz-packedq-win1` | [1d537a53d](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/1d537a53db52fe77e56bed282077d4f78dc7e9b5) | Build native packed FP8 quant only on shipped Early-Q |
| `ada-v82-rtz-rank32-win1` | [4f77fc078](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/4f77fc0788b4eaf371d1271816f43a0c5e81eb90) | Build guarded Astra5 Rank32 lattice on shipped Early-Q |
| `ada-v83-dll-win1` | [f79aabb61](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/f79aabb6133ba2794b54e2a35002a9ffd68112fb) | Build Ada V83 Windows DLL and SM89 audit only |
| `ada-v84-host-win1` | [6898da28f](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/6898da28fe9b9f8406ca669bfe985c8353585dde) | Build and verify Ada V84 Windows verifier host only |
| `ada-v85-host-win1` | [5098d22fe](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/5098d22feb91d9d74220f0c1b5f2c8243133a2c5) | Build and verify Ada V85 Windows verifier host only |
| `ada-v86-host-win1` | [d56c84475](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/d56c84475687a8cb7f2607eb29f44b00cf196d7f) | Build and verify Ada V86 Windows CPU host only |
| `ada-v87-host-win1` | [2edce8e14](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/2edce8e14956f5713ceeeeda91232dd34ef27674) | Build and verify Ada V87 Windows host only |
| `ada-v88-host-win1` | [866b1d703](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/866b1d70370c51a88cd237b1e0240d6374e69c3b) | Build and verify Ada V88 Windows host only |
| `ada-v89-host-win1` | [b9f3abe83](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/b9f3abe83f44346cc0e7a36aa25ca69b9f1e3732) | Build and verify Ada V89 Windows host only |
| `ada-v90-dll-win1` | [83d21caa0](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/83d21caa08d720749a4dd2e4db4fd17129b4fd71) | Build and verify Ada V90 Windows SM89 DLL only |
| `ada-v90-dll-win2` | [b88da733f](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/b88da733f1678fb1a72cc6d64263d95dd0a8b836) | Build Ada V90 DLL with an absolute MSVC test include |
| `ada-v90-dll-win3` | [a292296eb](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/a292296eb0ad88fd019ae250fa9de0dec5dbef59) | Check isolated Ada V90 CUDA compilation without publishing a DLL |
| `ada-v90-host-win1` | [548080785](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/548080785811fdb6bc26be9c34db8c6630f709fb) | Build and verify Ada V90 Windows client only |
| `ada-v90-host-win2` | [bd37f96d6](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/bd37f96d6ceb29c15f8903173984e70ab531703e) | Verify V90 Host backend behavior instead of a compiler string layout |
| `ada-v91-dll-clean1` | [b2e99d3bc](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/b2e99d3bc68590a9339cdcb67b5c4754bb3db00d) | Clean compile pinned V91B production DLL without build cache |
| `ada-v91-dll-win1` | [2f94025c8](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/2f94025c80209fb550f48f343cddb0aaa2a0580d) | Build and verify Ada V91 Windows busy-wait and blocking DLL pair |
| `ada-v91-dll-win2` | [7fb9b8e56](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/7fb9b8e56d75ce08d37b75d7c182e241c5e5e793) | Verify V91 DLLs against the exact original CUDA linker metadata and kernels |
| `ada-v92-fixed-host-win1` | [a322a668f](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/a322a668f23bcb4ae35adcbac8580730804d7b50) | Build and verify fixed Ahead AVX2 V92 Windows EXE with original official dual proofs |
| `ada-v92-fixed-host-win2` | [1b076aecc](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/1b076aecc4e60e94328073b56310dafaa7600d4e) | Check fixed V92 help and confirm the removed serial mode is rejected |
| `ada-v92-host-clean1` | [3a18d7c32](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/3a18d7c322a00dcc4a2e43c0cf6d496882c6b42d) | Clean compile pinned V92 production EXE without build cache |
| `ada-v92-host-win1` | [53df8a308](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/53df8a308e6fefbbb3fecae56638e0c2b532de94) | Build and verify Ada V92 Windows CPU diagnostics host |
| `ada-v92-lease3-b320-win1` | [8e0ea4d5f](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/8e0ea4d5f8f2fc46b642879be6cd8f8c1b18699c) | Build the reviewed three-lease Host with fixed 320-slot B cache |
| `ada-v92-lease3-win1` | [b4f779d87](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/b4f779d875d1aff018bd93a0b47678b909960999) | Build fixed V92 Host with three in-flight groups |
| `ada-v93-host-win1` | [5e208a56e](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/5e208a56ed56aa921740ed352bee4b66e1c7174b) | Build and verify Ada V93 Windows A preparation test host |
| `ada-v93-host-win2` | [50e1bd855](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/50e1bd8554b224fa633c0310abfb8147e98b84e3) | Fix V93 Windows test source receipt validation |
| `ada-v93-host-win3` | [be58fd00f](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/be58fd00f655d5fc16b003d5dbf25f84d62ae995) | Build V93 with exact watchdog trial resolution |
| `ada-v94-pair-win1` | [90b627587](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/90b627587d004cdd5800ed857b2120291a81dbe0) | Build and verify matched Ada V94 Windows pair |
| `ada-v94d-pair-win1` | [11476860f](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/11476860f0f92163c9821b7f7a8ceee558b28e6a) | Build matched Ada V94D diagnostic pair |
| `ada-v95-r256-admission-win1` | [f01b1d022](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/f01b1d0220f3776e7122a504e4cb0f6e00c0cdae) | Build Ada V95.1 by repairing the sixteen-sample production admission |
| `ada-v95-r256-dll-win1` | [8f78b77b0](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/8f78b77b06f2e314e810252c61c3edd44ba49f18) | Build and audit the exact radix256 Ada V95 Windows DLL |
| `ada-v95-r256-dll-win2` | [cf459f387](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/cf459f387bb74f792fd00d57a34192c0c5841b4e) | Verify the non-executable CUDA linker metadata in the Ada V95 DLL |
| `ada-v95-r256-dll-win3` | [0d40fa662](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/0d40fa662d1ef160b006c1cab561f99a4fccf785) | Build Ada V95 with exact SM89 and CUDA linker section checks |
| `ada-v97-popc1-dll-win1` | [fa2720029](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/fa2720029f8d7f510704ee0c77a35988a088ad57) | Build exact Ada V97 POPC1 Windows DLL |
| `ada-v971-popc1-dll-win1` | [c496efd6b](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/c496efd6b14cdbd9fbbb0037d3c182f35ea6b605) | Build Ada V97.1 Windows diagnostic DLL on pinned V92/V91 baseline |
| `h1-hopper-replay` | [ef11c7c69](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/ef11c7c69842d170fa4f8b9305687bcdcac747e0) | H1: Hopper reference and native Ada K128 offline comparator, preserve B200 ABI |
| `h2-hopper-multi` | [97f97cb96](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/97f97cb9678a7b852cbe838df1c9d27621130daa) | H2: seven Hopper offline candidates, exact INT8 high-limb correction and subgroup baselines |
| `h3-hopper-split32` | [bceed46b0](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/bceed46b0d4d2403cf1b0ddf444bc86ff4b67cf9) | H3: V50 shared Toom Split32 Hopper replay and compact product LUT exact candidates |
| `h4-hopper-narrow` | [22d6c0763](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/22d6c0763ebc22c47d9978b4e47293668945a8d8) | H4: bounded 32-bit Hopper residue, half-column lifetime, prepack and paired full-shape gates |
| `main` | [a104da6fe](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/a104da6fe19b6c4232ab7f91340c77daff7f6ceb) | CI: V53 cached payload-only build with bounded encoding search and runtime version check |
| `v40-ada-native-fp8-tile-reuse` | [7794b4467](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/7794b44670d861deff303f1838e1c7566dceec20) | V40 target larger B operand reuse with 128x32 Ada FP8 CTA |
| `v43-adaptive-crt1` | [93fb9d200](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/93fb9d200385cd7a5a3fde686df59c4a071f4c30) | V43: add prepacked mod-255 Ada FP8 correction candidate |
| `v44-scan32` | [14df0a64e](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/14df0a64e17287201bcf5a0af0fee3d0abc3dcff) | V44: deepen SCAN32 with one-hit replay and signed wide-MAD candidates |
| `v45-scan32` | [145c1494a](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/145c1494a9feb15c10f2a382935869e8e9e82ef9) | V45: add exact radix-4096 split SCAN32 candidates and SASS diagnostics |
| `v46-scan32` | [39c388878](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/39c388878e49243156abc9845c69238ce0be57a0) | V46: build ABI-1 DLL only with existing source-keyed incremental object cache |
| `v47-scan32` | [080a3a1f0](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/080a3a1f069bbe83b3d36b08295a9dda1338b046) | V47: add incremental payload-only CUDA build workflow |
| `v48-scan32` | [504375ca4](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/504375ca460bed3caca8ba71a1924c2bfa4462d8) | V48: honor RAW bypass in paired-output replay path |
| `v49-scan32` | [d54c422ea](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/d54c422eac52d9d4289c8d4dab451dea2aec740c) | Add V50 CI workflow for draft PR validation |
| `v50-lattice-crt` | [d6737f451](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/d6737f45196dec02c31fdf05811ed0e81d4885b8) | V50: remove obsolete CRT modes and specialize the lattice correction |
| `v50-scan32` | [332f27046](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/332f27046f5200fb8be8eb3b8a4cfb6d355e0fc6) | docs: persist algorithm audit and mandatory novelty gate (AGENTS.md) |
| `v51-lattice-crt` | [e44d4a0b5](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/e44d4a0b5cac3d0ce67b72be4fc588308bb42546) | V51: trigger first native lattice CRT2 payload build |
| `v52-lattice-crt3` | [4af407d97](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/4af407d9767812f5edaa1d42a2c7c839ea271b0d) | docs: persist algorithm audit and mandatory novelty gate (AGENTS.md) |
| `v53-fp8-bands` | [c524bfb73](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/c524bfb7311636004ad5acdfcfd38985a57f08a5) | CI: V53 cached payload-only build with bounded encoding search and runtime version check |
| `v54-scan32-pipeline` | [b69bf4722](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/b69bf47224b44786fa066e654d60377580eb8482) | V54: label exact MODE18 diagnostic instantiation |
| `v55-replay46-profile` | [cbe747047](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/cbe74704729acf69c0514af910395c2af7f1c4aa) | V56: isolate Replay46 stages with low-register diagnostics |
| `v57-onehit-residue46` | [3f567692f](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/3f567692f421683ad169c5a0892a689f8aa8123c) | ci: build incremental V57 one-hit Residue46 payload |
| `v58-plane-anchor-pairmax` | [c02b871fd](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/c02b871fd954432dabd594964dbcb7033fec3209) | V58: build ABI-1 pairmax payload with incremental CUDA object cache |
| `v59-uger-pairmin` | [4cee2af72](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/4cee2af7201d9f399c71abaa20377221f3b07fb0) | V59: trigger incremental ABI1 Windows DLL build for packed-grid candidate |
| `v60-uger-cost-audit` | [aca60cbd2](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/aca60cbd2c5d76dba81b96b0f27677fcda50fe33) | V60: instrument UGER costs and keep MODE18 as mining baseline |
| `v61-grid-exact` | [d40fd8aa6](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/commit/d40fd8aa69e089d6770a8e778bc47b3c75fbecb8) | research: mark V61 grid-exact blocked by current policy gate |

## 迁移验收

- [创建标签](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/actions/runs/49008040413) 后逐个核对了 115 个原分支与标签。独立空仓库通过标签恢复了 QEarly F DLL 分支，提交为 f1f6352d。
- [清理历史分支](https://github.com/MonaziteC/pearl_miner_for_ada_fp8/actions/runs/49008988386) 对 112 个未变更的分支检查提交并原子删除，随后复核标签。一次性迁移流程已移除。
- 工作分支为 main、dev、astra1–astra5。另留 v49-scan32 和 v50-scan32 供现有 PR 使用。旧分支链接可按本表改为提交链接。历史原始产物可能已过期，提交和标签可长期检出。
