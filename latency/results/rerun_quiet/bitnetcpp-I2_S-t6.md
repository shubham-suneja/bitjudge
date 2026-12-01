load_before: 0.92 3.54 5.05 2/1235 4102170
other procs >20% CPU (top snapshot):
  MiB Swap:  32735.0 total,  30244.5 free,   2490.5 used.  59780.0 avail Mem 
2026-10-03T16:53:36+02:00
| model                          |       size |     params | backend    | threads |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | --------------: | -------------------: |
| bitnet-b1.58 2B Q1_0           |   1.10 GiB |     2.41 B | CPU        |       6 |           pp512 |        164.88 ± 2.28 |
| bitnet-b1.58 2B Q1_0           |   1.10 GiB |     2.41 B | CPU        |       6 |          pp1024 |        156.04 ± 0.35 |
| bitnet-b1.58 2B Q1_0           |   1.10 GiB |     2.41 B | CPU        |       6 |          pp2048 |        139.13 ± 0.44 |

build: 390c307 (1)
load_after: 6.23 4.73 5.29 1/1230 4106445
