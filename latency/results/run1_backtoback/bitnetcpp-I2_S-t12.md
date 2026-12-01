load_before: 6.14 7.76 7.67 1/1225 4061046
other procs >20% CPU (top snapshot):
  MiB Swap:  32735.0 total,  30238.7 free,   2496.2 used.  59796.1 avail Mem 
2026-10-03T16:30:28+02:00
| model                          |       size |     params | backend    | threads |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | --------------: | -------------------: |
| bitnet-b1.58 2B Q1_0           |   1.10 GiB |     2.41 B | CPU        |      12 |           pp512 |        172.60 ± 2.44 |
| bitnet-b1.58 2B Q1_0           |   1.10 GiB |     2.41 B | CPU        |      12 |          pp1024 |        163.10 ± 3.28 |
| bitnet-b1.58 2B Q1_0           |   1.10 GiB |     2.41 B | CPU        |      12 |          pp2048 |        146.47 ± 1.36 |

build: 390c307 (1)
load_after: 11.56 9.36 8.28 1/1252 4065091
