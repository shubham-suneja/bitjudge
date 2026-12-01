load_before: 5.74 8.89 7.97 1/1240 4056847
other procs >20% CPU (top snapshot):
  MiB Swap:  32735.0 total,  30238.7 free,   2496.2 used.  59287.4 avail Mem 
2026-10-03T16:27:59+02:00
| model                          |       size |     params | backend    | threads |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | ------: | --------------: | -------------------: |
| bitnet-b1.58 2B Q1_0           |   1.10 GiB |     2.41 B | CPU        |       6 |           pp512 |        165.25 ± 1.36 |
| bitnet-b1.58 2B Q1_0           |   1.10 GiB |     2.41 B | CPU        |       6 |          pp1024 |        155.18 ± 0.66 |
| bitnet-b1.58 2B Q1_0           |   1.10 GiB |     2.41 B | CPU        |       6 |          pp2048 |        138.52 ± 0.48 |

build: 390c307 (1)
load_after: 6.14 7.76 7.67 2/1225 4061042
