load_before: 0.92 3.15 4.62 1/1260 4110543
other procs >20% CPU (top snapshot):
  MiB Swap:  32735.0 total,  30245.0 free,   2490.0 used.  59781.1 avail Mem 
2026-10-03T16:58:15+02:00
| model                          |       size |     params | backend    | threads |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | --------------: | -------------------: |
| bitnet-b1.58 2B Q1_0           |   1.10 GiB |     2.41 B | CPU        |      12 |           pp512 |        176.91 ± 3.73 |
| bitnet-b1.58 2B Q1_0           |   1.10 GiB |     2.41 B | CPU        |      12 |          pp1024 |        166.62 ± 1.77 |
| bitnet-b1.58 2B Q1_0           |   1.10 GiB |     2.41 B | CPU        |      12 |          pp2048 |        146.87 ± 1.27 |

build: 390c307 (1)
load_after: 10.98 6.39 5.62 1/1224 4114618
