# Hardware Expectations Matrix — `v1.3-frontier` (`RTX 3060+`)

**Date:** 2026-12-26  
**Models:** `rjevans/Muse-Glimmer-1.5-30B-ExecuTorch-CUDA` (`sm120/` @ `1ca9a7df`, `sm89/` & `sm86/` @ `49115a1f`) — all three architectures run `f5-frontier-v1` (`TidalDecode-3L` `ns=64` anchor, `SUB_M=8` merge, `num_stages=3` SW, `forward_tree_{32,64}`, pure-Triton `XAttention`, `max_seq_len=524288`).  
**Runtime:** `workers/c20` (`GLIBC_2.34`), default `tree=32, gate=65536`, `SAM-in-Tree`, `L=0`.

> **Key rule for 12 GB and 16 GB cards:** Decode speed is set almost entirely by **PCIe host-to-device (H2D) bandwidth**, **not** GPU compute! Before comparing two 12 GB or 16 GB numbers, always check the **PCIe link & measured H2D GB/s** column.

---

## 1. The PCIe Wire-Speed Law (12 GB & 16 GB Cards)

When weights stream over PCIe each verify step, `vstep_ms` follows a razor-sharp linear law:

| VRAM Tier & Arch | Streamed Bytes / Step | Gen5 x16 (`~58 GB/s`) | Gen4 x16 (`~28 GB/s`) | Gen4 x8 / Gen3 x16 (`11–13.7 GB/s`) | Gen3 x8 (`~5.9 GB/s`) |
|---|---|---|---|---|---|
| **16 GB `sm_120`** (`18mlp`, NVFP4) | `~4.04 GB` | **`~75 ms`** (`70–160+ tok/s`) | `~145 ms` (`35–80 tok/s`) | **`293–313 ms`** (`18–47 tok/s`) | `~685 ms` (`8–15 tok/s`) |
| **16 GB `sm_89`/`sm_86`** (`14mlp`, INT4) | `~2.95 GB` | *(card max Gen4)* | `~105 ms` (`45–90+ tok/s`) | **`224–271 ms`** (`17–36 tok/s`) | `~500 ms` (`10–20 tok/s`) |
| **12 GB `sm_120`** (`40mlp`, NVFP4) | `~9.05 GB` | `~166 ms` (`32–46+ tok/s`) | **`321 ms`** (`33–58 tok/s`) | `~695 ms` (`10–20 tok/s`) | `~1,530 ms` (`4–8 tok/s`) |
| **12 GB `sm_89`/`sm_86`** (`36mlp`, INT4) | `~7.55–8.5 GB` | *(card max Gen4)* | `~270–305 ms` (`25–45 tok/s`) | **`562–721 ms`** (`7–13 tok/s`) | **`1,300 ms`** (`3–6 tok/s`) |

**Measured proof:** Every single cloud card landed within `0.1–3%` of `streamed_bytes / H2D_GBs`:
- `RTX 4070 Ti SUPER` (`10.88 GB/s`): `2.95 / 10.88 = 271.1 ms` vs **`270.9 ms`** measured
- `RTX 4070` (`13.44 GB/s`): `7.55 / 13.44 = 561.8 ms` vs **`561.5 ms`** measured
- `RTX 4070 SUPER` (`5.89 GB/s`): `7.65 / 5.89 = 1,298.8 ms` vs **`1,299–1,301 ms`** measured
- `RTX 5070 Ti` (`13.05 GB/s`): `4.04 / 13.05 = 309.6 ms` vs **`312.7 ms`** measured

**Note on `x8` vs `x16` GPUs:** `RTX 5060 Ti` and `RTX 4060 Ti 16 GB` are physically wired for **8 PCIe lanes (`x8`)**. A `4060 Ti` tops out at **Gen4 x8 (`~13.3 GB/s`)**; a `5060 Ti` hits **Gen4 x8 (`~13.7 GB/s`)** on Gen4 motherboards or **Gen5 x8 (`~27 GB/s`, ~2× faster)** on Gen5 motherboards.

---

## 2. 24–32 GB GPUs (100% VRAM Resident — Zero PCIe Streaming!)

Recommended launcher: **`bash scripts/serve_local_24gb.sh`** (`--context 262144` or `524288`).  
PCIe bandwidth does **not** affect decode speed on these cards — everything fits in VRAM up through `480K`.

| GPU | Arch | Host PCIe (H2D) | `short` / `reason` / `med_code` | `32K` Agent (overall / edit / `vstep`) | `128K` (read / decode / needles) | `240K` (read / decode / needles) | `480K` (read / decode / needles) | Peak VRAM | Quality Gates |
|---|---|---|---|---|---|---|---|---|---|
| **RTX 5090** (32 GB) | `sm_120` | Gen5 x16 | **`415.4` / `408.2` / `301.2`** | **`335.7` / `310.1`** / **`19.98 ms`** *(`lin16`: `15.99 ms`)* | `17.3s` (`7,404`) / **`277–456`** / **`6/6`** | `39.0s` (`6,157`) / **`349–508`** / **`6/6`** | `106.3s` (`4,518`) / **`312–404`** / **`6/6`** | `24.1 GB` | **`18/18`**, **`GSM8K 98.0%`**, `5/5` parity, `0` fb/OOM |
| **RTX 4090** (24 GB) | `sm_89` | Gen3 x16 (`11.8`) | **`286.6` / `293.2` / `186.9`** | **`217.9` / `225.7`** / **`25.13 ms`** *(`-8.0%` vs `f3`)* | `26.4s` (`4,858`) / **`212–379`** / **`6/6`** | `56.9s` (`4,222`) / **`249–339`** / **`6/6`** | `147.1s` (`3,266`) / **`197–285`** / **`6/6`** | `20.0 GB` | **`18/18`**, **`GSM8K 98.0%`**, `5/5` parity (`1/5` full), `0` fb/OOM |
| **RTX 3090** (24 GB) | `sm_86` | Gen4 x8 (`12.8`) | **`223.4` / `255.1` / `212.0`** | **`189.9` / `226.5`** / **`34.09 ms`** *(`+69.2%` vs `f3`)* | `56.0s` (`2,289`) / **`184–279`** / **`6/6`** | `122.5s` (`1,961`) / **`170–215`** / **`6/6`** | `320.7s` (`1,498`) / **`151–234`** / **`6/6`** | `19.9 GB` | **`18/18`**, **`GSM8K 98.0%`**, `5/5` parity, `0` fb/OOM |

### Flagship Upgrades: `v1.3-frontier` (`f5 + c20`) vs `v1.0-frontier` (`f3 + c16`)

| GPU | `32K` Agent `vstep` | `32K` Agent Overall | `128K` Prefill | `240K` Decode Peak | `480K` `vstep` | `480K` Decode |
|---|---|---|---|---|---|---|
| **RTX 4090** | `27.31 →` **`25.13 ms` (`-8.0%`)** | `236.3 → 217.9` *(edit **`225.7`**)* | `4,781 →` **`4,858 tok/s`** | `260.3 →` **`339.0 tok/s` (`+30.2%`)** | `29.2–41.0 →` **`26.4–27.1 ms` (`-35%`)** | `180–275 →` **`197–285 tok/s`** |
| **RTX 3090** | `45.52 →` **`34.09 ms` (`-25.1%`)** | `112.2 →` **`189.9 tok/s` (`+69.2%`)** | `2,042 →` **`2,289 tok/s` (`+12.1%`)** | `163.9 →` **`214.8 tok/s` (`+31.1%`)** | `78.8–81.9 →` **`37.3–40.0 ms` (`-53%`)** | `108–132 →` **`151–234 tok/s` (`+40–77%`)** |

---

## 3. 16 GB GPUs (Hybrid VRAM + Async Double-Buffered DMA)

Recommended launcher: **`bash scripts/serve_local_16gb.sh --profile balanced-256k`** (auto-selects `18mlp` / `144 MiB` ring on `sm_120`, `14mlp` / `134 MiB` ring on `sm_89`/`sm_86`).

| GPU | Arch | MLPs | Measured Host PCIe (H2D) | `short` / `reason` / `med` | `32K` Agent (overall / edit / `vstep`) | `128K` (read / decode / needles) | Peak VRAM | Fallbacks | Typical Desktop Gen4/Gen5 Expectation |
|---|---|---|---|---|---|---|---|---|---|
| **RTX 5080** *(local)* | `sm_120` | `18` | **Gen5 x16 (`57.7 GB/s`)** | — | **`68.8` / `65.2`** / **`74.88 ms`** *(`16mlp`: `161.5` / `66.9 ms`)* | `33.9s` / **`69.5–106.4`** / **`6/6`** | `15,530 MiB` | **`0` / `0` / `0`** | **Measured on desktop Gen5 x16** (`16mlp` hits `240K 6/6`, `221 kv_fb`) |
| **RTX 5070 Ti** | `sm_120` | `18` | Gen3 x16 Xeon (`13.05 GB/s`) | `21.2` / `21.2` / `32.7` | `18.6` / `17.6` / `312.7 ms` | `81.8s` / `16.5–25.5` / **`6/6`** | `15,818 MiB` | `10 kv_fb, 1 alloc_fb, 0 OOM`* | **Gen5 x16:** `~75 ms`, `~65–120 tok/s` · **Gen4 x16:** `~145 ms`, `~35–70 tok/s` |
| **RTX 5060 Ti 16G** | `sm_120` | `18` | Gen4 **x8** (`13.65 GB/s`) | `23.4` / `22.9` / `14.8` | **`35.8` / `47.0`** *(T4 `101.9`)* / `293.5 ms` | `81.6s` / `17.4–26.6` / **`6/6`** | `15,770 MiB` | **`0` / `0` / `0`** | Physically `x8`: **Gen5 x8:** `~150 ms`, `~40–90 tok/s` · **Gen4 x8:** as measured |
| **RTX 4080 / 4080S** | `sm_89` | `14` | Gen3 x16 Ryzen 3900X (`13.07 GB/s`) | **`31.9` / `32.0` / `24.1`** | **`28.0` / `26.2`** *(T4 `72.6`)* / **`225.2 ms`** | `57.9s` (`2,212`) / **`22.6–35.5`** / **`6/6`** | `15,345 MiB` | **`0` / `0` / `0`** | **Gen4 x16:** `~105 ms`, **`~50–90+ tok/s`** |
| **RTX 4070 Ti SUPER** | `sm_89` | `14` | Gen3 x16 Xeon (`10.88 GB/s`) | `25.0` / `23.6` / `15.8` | `17.3` / `15.6` / `270.9 ms` | `71.0s` (`1,805`) / `18.8–29.6` / **`6/6`** | `15,314 MiB` | **`0` / `0` / `0`** | **Gen4 x16:** `~105 ms`, **`~45–85+ tok/s`** |
| **RTX 4060 Ti 16G** | `sm_89` | `14` | Gen4 **x8** (`13.34 GB/s`) | `27.2` / `32.5` / `18.7` | **`25.4` / `21.9`** *(T4 `75.5`)* / **`224.2 ms`** | `88.1s` (`1,455`) / **`22.1–35.2`** / **`6/6`** | `15,178 MiB` | **`0` / `0` / `0`** | Physically `x8` (max Gen4): **measured speed IS the ceiling** |

*\*`RTX 5070 Ti` triggered `10 kv_fb` + `1 alloc_fb` gracefully only at the tail of `128K` turn 3 (~129.7K tokens) with `0` OOM and `6/6` exact needles.*  
*Notice why Ada `14mlp` (`224–225 ms`) beats Blackwell `18mlp` (`293–313 ms`) at the same `~13 GB/s` PCIe speed: Ada's INT4 `.ptd` is `1.4 GB` smaller and `14mlp` streams `~1.09 GB` less per step!*

---

## 4. 12 GB GPUs (`≤10–10.7 GB` VRAM — Full 4-Bit Weights!)

Recommended launcher: **`bash scripts/serve_local_12gb.sh --profile balanced-128k`** (or `--profile deep-256k --tiered-256k` for Anchor-Pinned Host KV Tiering up to `240K`).

| GPU | Arch | MLPs (bal / tier) | Measured Host PCIe (H2D) | `short` / `med` | `32K` Agent (overall / edit / `vstep`) | `128K` Tiered (read / decode / needles) | Peak VRAM (bal / tier) | Fallbacks | Typical Desktop Gen4/Gen5 Expectation |
|---|---|---|---|---|---|---|---|---|---|
| **RTX 5070** | `sm_120` | `40` / `42` | **Gen4 x16 (`28.38 GB/s`)** | **`20.1` / `13.4`** | **`32.9` / `57.5`** *(T6 `66.4`)* / **`320.7 ms`** | `169.5s` (`756`) / **`14.4–27.1`** / **`6/6`** *(`240K`: `6/6` incl_r†)* | `10,672` / `9,794 MiB` | **`0` / `0` / `0`** | **Gen5 x16 (prior `f3`):** `165.8 ms`, `31.6–46.3 tok/s`, `12/12` @ 240K |
| **RTX 4070** | `sm_89` | `36` / `37` | Gen4 **x8** (`13.44 GB/s`) | `10.3` / `8.5` | `12.1` / `12.7` *(T3 `26.8`)* / `561.5 ms` | `349.6s` (`367`) / `8.9–12.6` / **`6/6`** | `10,402` / `9,384 MiB` | **`0` / `0` / `0`** | **Gen4 x16:** `~270 ms`, **`~25–50 tok/s`** (`~2.1×` faster) |
| **RTX 4070 SUPER**‡ | `sm_89` | `36` | Gen3 **x8** (`5.89 GB/s`) | `5.3` / `4.3` | `3.0–6.0` (t1–t4) / `1,299 ms` | *(partial — stopped on x8 riser)* | — | — | **Gen4 x16:** `~270 ms`, **`~25–55 tok/s`** (`~4.8×` faster) |
| **RTX 3080 Ti** | `sm_86` | `36` / `37` | Gen3 x16 Xeon (`11.96 GB/s`) | `9.5` / `7.8` | `9.1` / `8.0` *(T4 `29.3`)* / `643.8 ms` | `533.5s` (`240`) / `7.2–11.2` / **`6/6`** | `10,242` / `9,498 MiB` | **`0` / `0` / `0`** | **Gen4 x16:** `~275 ms`, **`~20–45 tok/s`** (`~2.3×` faster) |
| **RTX 3060 12G** | `sm_86` | `36` / `37` | Gen3 x16 Xeon (`11.79 GB/s`) | `9.7` / `6.5` | `7.1` / `6.4` *(T2 `10.9`)* / `720.9 ms` | `574.9s` (`223`) / `6.9–10.6` / **`6/6`** | `10,031` / `9,333 MiB` | **`0` / `0` / `0`** | **Gen4 x16 (prior `c11`):** `319 ms`, `12–19` / `36–42 edit` (`~2.4×` faster) |

*†On `sweep-5070-v13` `240K`, `turn2_cached_diff` hit `max_tokens=256` inside reasoning with **`needle_hits_incl_reasoning=2/2`**, so total `128K + 240K` recall is **`12/12` incl. reasoning** (`10/12` in final `content` only). Cold read `547.6s` (`438.5 tok/s`), `13.8–26.0 tok/s`, cached TTFT `3.48–3.87s`.*  
*‡`sweep-4070ti-v13` matched a `RTX 4070 SUPER` on an unusual Gen3 x8 Xeon riser (`5.89 GB/s`). Use a normal Gen4 x16 desktop slot for expected `~25–55 tok/s`.*

---

## 5. Run Artifacts Index

- **Exports:** `export-sm120-f5-frontier-v1`, `export-sm89-f5-frontier-v1` (`$0.97`), `export-sm86-f5-frontier-v1` (`$0.68`)
- **Pulled `v1.3` summaries:** `/mnt/data/muse-opt/runs/exp-5090-f5-val/`, `/mnt/data/muse-opt/runs/local-5080/f5-val/`, `/mnt/data/muse-opt/runs/sweep-{5070ti,5060ti,5070,4090,4080s,4070tis,4060ti,4070,3090,3080ti,3060}-v13/`
- **Every completed card tested:** **`100%` `128K` exact needle recall (`6/6` on all 13 completed full-sweep cards)** and **`0` OOMs** across every GPU from RTX 3060 12 GB to RTX 5090 32 GB.
