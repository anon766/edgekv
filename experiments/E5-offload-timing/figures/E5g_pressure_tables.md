# Pressure set: loss above the no-pressure floor (added delay, s)

floor = retain/LRU on an unbounded device (holds every session); loss = added delay − floor.


## rtx3090_24g, launch sim, prefill x1, link lan_1g

| arm | 8 sess. | 12 sess. | 16 sess. | 24 sess. | 32 sess. |
|---|---|---|---|---|---|
| floor (unbounded device, retain) | 21 | 32 | 42 | 65 | 83 |
| retain (LRU-leaf) | 10 | 20 | 27 | 30 | 37 |
| retain by known return | 7 | 13 | 22 | 26 | 35 |
| Belady, trace order (approx.) | 6 | 12 | 22 | 28 | 36 |
| write back on eviction (LRU+demote) | 62 | 109 | 142 | 181 | 273 |
| write back if cheaper (cost-aware) | 10 | 20 | 27 | 30 | 37 |
| evict by known return, write back lazily | 51 | 79 | 126 | 161 | 280 |
| evict by known return, write back if cheaper | 7 | 13 | 22 | 26 | 35 |
| LRU write-back on eviction + JIT prefetch | 44 | 47 | 110 | 330 | 648 |
| evict by known return, lazy write-back + JIT prefetch | 30 | 46 | 106 | 262 | 651 |
| evict by known return, write back if cheaper + JIT prefetch | 7 | 13 | 22 | 26 | 35 |
| … + backlog-aware JIT prefetch | 30 | 44 | 117 | 351 | 645 |
| LRU write-back on eviction + backlog-aware JIT prefetch | 42 | 53 | 129 | 463 | 669 |
| offload only under memory pressure, JIT | 10 | 13 | 28 | 32 | 68 |
| under pressure: drop or offload, whichever is cheaper | 20 | 25 | 29 | 33 | 39 |
| offload when up-link idle, JIT | 10 | 13 | 30 | 33 | 48 |
| offload if stall ≥2× round trip, JIT | 10 | 13 | 28 | 32 | 68 |
| every stall: drop or offload, whichever is cheaper | 22 | 27 | 31 | 33 | 40 |
| **best arm** | Belady, trace order (approx.): 6 (55 % of LRU’s loss) | Belady, trace order (approx.): 12 (59 % of LRU’s loss) | Belady, trace order (approx.): 22 (81 % of LRU’s loss) | retain by known return: 26 (87 % of LRU’s loss) | retain by known return: 35 (95 % of LRU’s loss) |

## rtx3090_24g, launch sim, prefill x1, link umass_dmz

| arm | 8 sess. | 12 sess. | 16 sess. | 24 sess. | 32 sess. |
|---|---|---|---|---|---|
| floor (unbounded device, retain) | 21 | 32 | 42 | 65 | 83 |
| retain (LRU-leaf) | 10 | 20 | 27 | 30 | 37 |
| retain by known return | 7 | 13 | 22 | 26 | 35 |
| Belady, trace order (approx.) | 6 | 12 | 22 | 28 | 36 |
| write back on eviction (LRU+demote) | 7 | 12 | 14 | 15 | 17 |
| write back if cheaper (cost-aware) | 14 | 25 | 34 | 36 | 44 |
| evict by known return, write back lazily | 6 | 9 | 12 | 14 | 16 |
| evict by known return, write back if cheaper | 10 | 16 | 28 | 33 | 41 |
| LRU write-back on eviction + JIT prefetch | 3 | 4 | 6 | 9 | 10 |
| evict by known return, lazy write-back + JIT prefetch | 3 | 4 | 6 | 9 | 9 |
| evict by known return, write back if cheaper + JIT prefetch | 24 | 30 | 35 | 37 | 41 |
| … + backlog-aware JIT prefetch | 3 | 4 | 6 | 9 | 9 |
| LRU write-back on eviction + backlog-aware JIT prefetch | 3 | 4 | 6 | 9 | 10 |
| offload only under memory pressure, JIT | 2 | 5 | 9 | 7 | 8 |
| under pressure: drop or offload, whichever is cheaper | 2 | 5 | 9 | 7 | 10 |
| offload when up-link idle, JIT | 2 | 5 | 9 | 7 | 8 |
| offload if stall ≥2× round trip, JIT | 2 | 5 | 9 | 7 | 8 |
| every stall: drop or offload, whichever is cheaper | 2 | 5 | 9 | 7 | 10 |
| **best arm** | under pressure: drop or offload, whichever is cheaper: 2 (16 % of LRU’s loss) | evict by known return, lazy write-back + JIT prefetch: 4 (22 % of LRU’s loss) | LRU write-back on eviction + JIT prefetch: 6 (21 % of LRU’s loss) | every stall: drop or offload, whichever is cheaper: 7 (23 % of LRU’s loss) | offload only under memory pressure, JIT: 8 (21 % of LRU’s loss) |

## rtx3090_24g, launch sim, prefill x1, link broadband_business

| arm | 8 sess. | 12 sess. | 16 sess. | 24 sess. | 32 sess. |
|---|---|---|---|---|---|
| floor (unbounded device, retain) | 21 | 32 | 42 | 65 | 83 |
| retain (LRU-leaf) | 10 | 20 | 27 | 30 | 37 |
| retain by known return | 7 | 13 | 22 | 26 | 35 |
| Belady, trace order (approx.) | 6 | 12 | 22 | 28 | 36 |
| write back on eviction (LRU+demote) | 9,921 | 12,717 | 16,753 | 14,004 | 10,188 |
| write back if cheaper (cost-aware) | 10 | 20 | 27 | 30 | 37 |
| evict by known return, write back lazily | 9,118 | 13,052 | 14,347 | 13,589 | 11,445 |
| evict by known return, write back if cheaper | 7 | 13 | 22 | 26 | 35 |
| LRU write-back on eviction + JIT prefetch | 10,485 | 15,849 | 18,789 | 19,131 | 17,236 |
| evict by known return, lazy write-back + JIT prefetch | 11,300 | 14,661 | 18,205 | 20,565 | 16,551 |
| evict by known return, write back if cheaper + JIT prefetch | 7 | 13 | 22 | 26 | 35 |
| … + backlog-aware JIT prefetch | 10,794 | 13,658 | 15,589 | 14,729 | 12,762 |
| LRU write-back on eviction + backlog-aware JIT prefetch | 10,507 | 13,362 | 15,240 | 15,696 | 12,158 |
| offload only under memory pressure, JIT | 10 | 20 | 37 | 700 | 1,122 |
| under pressure: drop or offload, whichever is cheaper | 20 | 25 | 29 | 33 | 39 |
| offload when up-link idle, JIT | 10 | 20 | 27 | 30 | 36 |
| offload if stall ≥2× round trip, JIT | 10 | 20 | 37 | 700 | 1,122 |
| every stall: drop or offload, whichever is cheaper | 22 | 27 | 31 | 33 | 40 |
| **best arm** | Belady, trace order (approx.): 6 (55 % of LRU’s loss) | Belady, trace order (approx.): 12 (59 % of LRU’s loss) | Belady, trace order (approx.): 22 (81 % of LRU’s loss) | retain by known return: 26 (87 % of LRU’s loss) | retain by known return: 35 (95 % of LRU’s loss) |

## rtx3090_24g, launch sim, prefill x1, link campus_wan_phoenix

| arm | 3 sess. | 4 sess. | 5 sess. | 6 sess. | 7 sess. | 8 sess. | 12 sess. | 16 sess. | 24 sess. | 32 sess. |
|---|---|---|---|---|---|---|---|---|---|---|
| floor (unbounded device, retain) | – | – | – | – | – | 21 | 32 | 42 | 65 | 83 |
| retain (LRU-leaf) | – | – | – | – | – | 10 | 20 | 27 | 30 | 37 |
| retain by known return | – | – | – | – | – | 7 | 13 | 22 | 26 | 35 |
| Belady, trace order (approx.) | – | – | – | – | – | 6 | 12 | 22 | 28 | 36 |
| write back on eviction (LRU+demote) | – | – | – | – | – | 2,732 | 4,301 | 5,272 | 4,729 | 3,986 |
| write back if cheaper (cost-aware) | – | – | – | – | – | 10 | 20 | 27 | 30 | 37 |
| evict by known return, write back lazily | – | – | – | – | – | 3,029 | 4,336 | 4,919 | 4,746 | 4,049 |
| evict by known return, write back if cheaper | – | – | – | – | – | 7 | 13 | 22 | 26 | 35 |
| LRU write-back on eviction + JIT prefetch | – | – | – | – | – | 4,203 | 6,144 | 6,408 | 7,970 | 6,920 |
| evict by known return, lazy write-back + JIT prefetch | – | – | – | – | – | 4,119 | 5,497 | 6,679 | 7,364 | 6,898 |
| evict by known return, write back if cheaper + JIT prefetch | – | – | – | – | – | 7 | 13 | 22 | 26 | 35 |
| … + backlog-aware JIT prefetch | – | – | – | – | – | 3,211 | 4,221 | 5,322 | 5,195 | 4,974 |
| LRU write-back on eviction + backlog-aware JIT prefetch | – | – | – | – | – | 3,252 | 4,824 | 5,076 | 5,182 | 4,753 |
| offload only under memory pressure, JIT | – | – | – | – | – | 40 | 104 | 196 | 410 | 671 |
| under pressure: drop or offload, whichever is cheaper | – | – | – | – | – | 20 | 25 | 29 | 33 | 39 |
| offload when up-link idle, JIT | – | – | – | – | – | 40 | 104 | 120 | 91 | 69 |
| offload if stall ≥2× round trip, JIT | – | – | – | – | – | 40 | 104 | 196 | 410 | 671 |
| every stall: drop or offload, whichever is cheaper | – | – | – | – | – | 22 | 27 | 31 | 33 | 40 |
| **best arm** | – | – | – | – | – | Belady, trace order (approx.): 6 (55 % of LRU’s loss) | Belady, trace order (approx.): 12 (59 % of LRU’s loss) | Belady, trace order (approx.): 22 (81 % of LRU’s loss) | retain by known return: 26 (87 % of LRU’s loss) | retain by known return: 35 (95 % of LRU’s loss) |

## rtx3090_24g, launch sim, prefill x4, link lan_1g

| arm | 8 sess. | 12 sess. | 16 sess. | 24 sess. | 32 sess. |
|---|---|---|---|---|---|
| floor (unbounded device, retain) | 93 | 145 | 191 | 307 | 420 |
| retain (LRU-leaf) | 46 | 89 | 163 | 260 | 585 |
| retain by known return | 30 | 68 | 129 | 258 | 565 |
| Belady, trace order (approx.) | 24 | 71 | 132 | 275 | 579 |
| write back on eviction (LRU+demote) | 73 | 104 | 164 | 190 | 357 |
| write back if cheaper (cost-aware) | 50 | 92 | 170 | 257 | 586 |
| evict by known return, write back lazily | 52 | 91 | 142 | 186 | 361 |
| evict by known return, write back if cheaper | 33 | 71 | 133 | 247 | 569 |
| LRU write-back on eviction + JIT prefetch | 46 | 64 | 128 | 299 | 597 |
| evict by known return, lazy write-back + JIT prefetch | 33 | 58 | 158 | 273 | 615 |
| evict by known return, write back if cheaper + JIT prefetch | 33 | 93 | 153 | 263 | 584 |
| … + backlog-aware JIT prefetch | 34 | 54 | 197 | 411 | 654 |
| LRU write-back on eviction + backlog-aware JIT prefetch | 43 | 57 | 174 | 444 | 656 |
| offload only under memory pressure, JIT | 15 | 34 | 64 | 138 | 361 |
| under pressure: drop or offload, whichever is cheaper | 45 | 54 | 85 | 201 | 497 |
| offload when up-link idle, JIT | 15 | 33 | 66 | 136 | 420 |
| offload if stall ≥2× round trip, JIT | 15 | 33 | 64 | 135 | 361 |
| every stall: drop or offload, whichever is cheaper | 42 | 54 | 81 | 195 | 477 |
| **best arm** | offload only under memory pressure, JIT: 15 (31 % of LRU’s loss) | offload when up-link idle, JIT: 33 (37 % of LRU’s loss) | offload only under memory pressure, JIT: 64 (40 % of LRU’s loss) | offload if stall ≥2× round trip, JIT: 135 (52 % of LRU’s loss) | write back on eviction (LRU+demote): 357 (61 % of LRU’s loss) |

## rtx3090_24g, launch sim, prefill x4, link umass_dmz

| arm | 8 sess. | 12 sess. | 16 sess. | 24 sess. | 32 sess. |
|---|---|---|---|---|---|
| floor (unbounded device, retain) | 93 | 145 | 191 | 307 | 420 |
| retain (LRU-leaf) | 46 | 89 | 163 | 260 | 585 |
| retain by known return | 30 | 68 | 129 | 258 | 565 |
| Belady, trace order (approx.) | 24 | 71 | 132 | 275 | 579 |
| write back on eviction (LRU+demote) | 10 | 15 | 24 | 59 | 173 |
| write back if cheaper (cost-aware) | 43 | 96 | 169 | 257 | 581 |
| evict by known return, write back lazily | 9 | 14 | 23 | 57 | 172 |
| evict by known return, write back if cheaper | 29 | 67 | 145 | 239 | 549 |
| LRU write-back on eviction + JIT prefetch | 6 | 9 | 18 | 51 | 166 |
| evict by known return, lazy write-back + JIT prefetch | 6 | 9 | 18 | 51 | 167 |
| evict by known return, write back if cheaper + JIT prefetch | 103 | 139 | 185 | 292 | 593 |
| … + backlog-aware JIT prefetch | 6 | 9 | 18 | 51 | 167 |
| LRU write-back on eviction + backlog-aware JIT prefetch | 6 | 9 | 18 | 51 | 166 |
| offload only under memory pressure, JIT | 8 | 18 | 24 | 64 | 196 |
| under pressure: drop or offload, whichever is cheaper | 8 | 16 | 24 | 64 | 224 |
| offload when up-link idle, JIT | 8 | 18 | 24 | 64 | 196 |
| offload if stall ≥2× round trip, JIT | 8 | 18 | 24 | 64 | 196 |
| every stall: drop or offload, whichever is cheaper | 8 | 18 | 24 | 61 | 253 |
| **best arm** | evict by known return, lazy write-back + JIT prefetch: 6 (13 % of LRU’s loss) | evict by known return, lazy write-back + JIT prefetch: 9 (10 % of LRU’s loss) | evict by known return, lazy write-back + JIT prefetch: 18 (11 % of LRU’s loss) | evict by known return, lazy write-back + JIT prefetch: 51 (20 % of LRU’s loss) | LRU write-back on eviction + JIT prefetch: 166 (28 % of LRU’s loss) |

## rtx3090_24g, launch sim, prefill x4, link broadband_business

| arm | 8 sess. | 12 sess. | 16 sess. | 24 sess. | 32 sess. |
|---|---|---|---|---|---|
| floor (unbounded device, retain) | 93 | 145 | 191 | 307 | 420 |
| retain (LRU-leaf) | 46 | 89 | 163 | 260 | 585 |
| retain by known return | 30 | 68 | 129 | 258 | 565 |
| Belady, trace order (approx.) | 24 | 71 | 132 | 275 | 579 |
| write back on eviction (LRU+demote) | 7,413 | 14,065 | 12,762 | 13,038 | 10,969 |
| write back if cheaper (cost-aware) | 46 | 89 | 163 | 260 | 585 |
| evict by known return, write back lazily | 8,092 | 14,055 | 13,876 | 12,352 | 11,652 |
| evict by known return, write back if cheaper | 30 | 68 | 129 | 258 | 565 |
| LRU write-back on eviction + JIT prefetch | 9,477 | 15,816 | 19,259 | 20,625 | 20,730 |
| evict by known return, lazy write-back + JIT prefetch | 8,505 | 13,516 | 20,574 | 18,904 | 20,439 |
| evict by known return, write back if cheaper + JIT prefetch | 30 | 68 | 129 | 258 | 565 |
| … + backlog-aware JIT prefetch | 8,887 | 11,002 | 15,626 | 15,056 | 12,322 |
| LRU write-back on eviction + backlog-aware JIT prefetch | 9,960 | 13,202 | 14,510 | 15,014 | 12,913 |
| offload only under memory pressure, JIT | 41 | 91 | 154 | 521 | 1,281 |
| under pressure: drop or offload, whichever is cheaper | 76 | 128 | 175 | 281 | 632 |
| offload when up-link idle, JIT | 41 | 91 | 154 | 242 | 571 |
| offload if stall ≥2× round trip, JIT | 41 | 91 | 154 | 538 | 1,281 |
| every stall: drop or offload, whichever is cheaper | 97 | 129 | 184 | 273 | 583 |
| **best arm** | Belady, trace order (approx.): 24 (51 % of LRU’s loss) | retain by known return: 68 (77 % of LRU’s loss) | retain by known return: 129 (79 % of LRU’s loss) | offload when up-link idle, JIT: 242 (93 % of LRU’s loss) | retain by known return: 565 (97 % of LRU’s loss) |

## rtx3090_24g, launch sim, prefill x4, link campus_wan_phoenix

| arm | 3 sess. | 4 sess. | 5 sess. | 6 sess. | 7 sess. | 8 sess. | 12 sess. | 16 sess. | 24 sess. | 32 sess. |
|---|---|---|---|---|---|---|---|---|---|---|
| floor (unbounded device, retain) | – | – | – | – | – | 93 | 145 | 191 | 307 | 420 |
| retain (LRU-leaf) | – | – | – | – | – | 46 | 89 | 163 | 260 | 585 |
| retain by known return | – | – | – | – | – | 30 | 68 | 129 | 258 | 565 |
| Belady, trace order (approx.) | – | – | – | – | – | 24 | 71 | 132 | 275 | 579 |
| write back on eviction (LRU+demote) | – | – | – | – | – | 2,226 | 3,889 | 4,858 | 4,015 | 3,652 |
| write back if cheaper (cost-aware) | – | – | – | – | – | 46 | 89 | 163 | 260 | 585 |
| evict by known return, write back lazily | – | – | – | – | – | 2,730 | 4,482 | 5,583 | 4,165 | 3,580 |
| evict by known return, write back if cheaper | – | – | – | – | – | 30 | 68 | 129 | 258 | 565 |
| LRU write-back on eviction + JIT prefetch | – | – | – | – | – | 3,021 | 6,054 | 7,917 | 6,215 | 5,222 |
| evict by known return, lazy write-back + JIT prefetch | – | – | – | – | – | 4,619 | 5,852 | 8,078 | 6,237 | 5,513 |
| evict by known return, write back if cheaper + JIT prefetch | – | – | – | – | – | 30 | 68 | 129 | 258 | 565 |
| … + backlog-aware JIT prefetch | – | – | – | – | – | 3,199 | 4,865 | 5,453 | 5,546 | 3,392 |
| LRU write-back on eviction + backlog-aware JIT prefetch | – | – | – | – | – | 2,892 | 4,529 | 5,551 | 4,530 | 3,740 |
| offload only under memory pressure, JIT | – | – | – | – | – | 88 | 147 | 253 | 616 | 722 |
| under pressure: drop or offload, whichever is cheaper | – | – | – | – | – | 76 | 128 | 175 | 281 | 632 |
| offload when up-link idle, JIT | – | – | – | – | – | 88 | 116 | 227 | 297 | 673 |
| offload if stall ≥2× round trip, JIT | – | – | – | – | – | 88 | 147 | 253 | 616 | 722 |
| every stall: drop or offload, whichever is cheaper | – | – | – | – | – | 97 | 129 | 184 | 273 | 583 |
| **best arm** | – | – | – | – | – | Belady, trace order (approx.): 24 (51 % of LRU’s loss) | retain by known return: 68 (77 % of LRU’s loss) | retain by known return: 129 (79 % of LRU’s loss) | retain by known return: 258 (99 % of LRU’s loss) | retain by known return: 565 (97 % of LRU’s loss) |

## rtx3090_24g, launch sim, prefill x10, link lan_1g

| arm | 8 sess. | 12 sess. | 16 sess. | 24 sess. | 32 sess. |
|---|---|---|---|---|---|
| floor (unbounded device, retain) | 270 | 431 | 560 | 950 | 1,303 |
| retain (LRU-leaf) | 118 | 400 | 1,484 | 3,314 | 5,565 |
| retain by known return | 137 | 349 | 1,434 | 3,255 | 5,556 |
| Belady, trace order (approx.) | 103 | 422 | 1,529 | 3,248 | 5,435 |
| write back on eviction (LRU+demote) | 71 | 134 | 250 | 941 | 3,427 |
| write back if cheaper (cost-aware) | 158 | 478 | 1,594 | 3,357 | 5,519 |
| evict by known return, write back lazily | 59 | 110 | 232 | 943 | 3,427 |
| evict by known return, write back if cheaper | 201 | 411 | 1,506 | 3,280 | 5,498 |
| LRU write-back on eviction + JIT prefetch | 52 | 110 | 261 | 976 | 3,499 |
| evict by known return, lazy write-back + JIT prefetch | 43 | 99 | 284 | 1,004 | 3,499 |
| evict by known return, write back if cheaper + JIT prefetch | 406 | 599 | 1,628 | 3,346 | 5,572 |
| … + backlog-aware JIT prefetch | 43 | 80 | 303 | 997 | 3,443 |
| LRU write-back on eviction + backlog-aware JIT prefetch | 51 | 110 | 309 | 963 | 3,445 |
| offload only under memory pressure, JIT | 24 | 71 | 289 | 1,873 | 4,379 |
| under pressure: drop or offload, whichever is cheaper | 36 | 81 | 310 | 2,067 | 4,739 |
| offload when up-link idle, JIT | 26 | 70 | 378 | 1,902 | 4,387 |
| offload if stall ≥2× round trip, JIT | 26 | 70 | 289 | 1,873 | 4,379 |
| every stall: drop or offload, whichever is cheaper | 41 | 74 | 292 | 1,882 | 4,576 |
| **best arm** | offload only under memory pressure, JIT: 24 (20 % of LRU’s loss) | offload when up-link idle, JIT: 70 (17 % of LRU’s loss) | evict by known return, write back lazily: 232 (16 % of LRU’s loss) | write back on eviction (LRU+demote): 941 (28 % of LRU’s loss) | evict by known return, write back lazily: 3,427 (62 % of LRU’s loss) |

## rtx3090_24g, launch sim, prefill x10, link umass_dmz

| arm | 8 sess. | 12 sess. | 16 sess. | 24 sess. | 32 sess. |
|---|---|---|---|---|---|
| floor (unbounded device, retain) | 270 | 431 | 560 | 950 | 1,303 |
| retain (LRU-leaf) | 118 | 400 | 1,484 | 3,314 | 5,565 |
| retain by known return | 137 | 349 | 1,434 | 3,255 | 5,556 |
| Belady, trace order (approx.) | 103 | 422 | 1,529 | 3,248 | 5,435 |
| write back on eviction (LRU+demote) | 16 | 37 | 118 | 682 | 3,333 |
| write back if cheaper (cost-aware) | 100 | 356 | 1,522 | 3,139 | 5,425 |
| evict by known return, write back lazily | 15 | 35 | 117 | 681 | 3,332 |
| evict by known return, write back if cheaper | 125 | 286 | 1,372 | 3,104 | 5,480 |
| LRU write-back on eviction + JIT prefetch | 13 | 30 | 112 | 828 | 3,397 |
| evict by known return, lazy write-back + JIT prefetch | 13 | 30 | 112 | 828 | 3,397 |
| evict by known return, write back if cheaper + JIT prefetch | 426 | 581 | 1,680 | 3,399 | 5,698 |
| … + backlog-aware JIT prefetch | 13 | 30 | 112 | 828 | 3,397 |
| LRU write-back on eviction + backlog-aware JIT prefetch | 13 | 30 | 112 | 827 | 3,397 |
| offload only under memory pressure, JIT | 31 | 60 | 140 | 917 | 3,691 |
| under pressure: drop or offload, whichever is cheaper | 22 | 60 | 140 | 881 | 3,849 |
| offload when up-link idle, JIT | 31 | 60 | 140 | 917 | 3,691 |
| offload if stall ≥2× round trip, JIT | 31 | 60 | 140 | 917 | 3,691 |
| every stall: drop or offload, whichever is cheaper | 31 | 60 | 140 | 895 | 3,972 |
| **best arm** | LRU write-back on eviction + JIT prefetch: 13 (11 % of LRU’s loss) | evict by known return, lazy write-back + JIT prefetch: 30 (8 % of LRU’s loss) | LRU write-back on eviction + JIT prefetch: 112 (8 % of LRU’s loss) | evict by known return, write back lazily: 681 (21 % of LRU’s loss) | evict by known return, write back lazily: 3,332 (60 % of LRU’s loss) |

## rtx3090_24g, launch sim, prefill x10, link broadband_business

| arm | 8 sess. | 12 sess. | 16 sess. | 24 sess. | 32 sess. |
|---|---|---|---|---|---|
| floor (unbounded device, retain) | 270 | 431 | 560 | 950 | 1,303 |
| retain (LRU-leaf) | 118 | 400 | 1,484 | 3,314 | 5,565 |
| retain by known return | 137 | 349 | 1,434 | 3,255 | 5,556 |
| Belady, trace order (approx.) | 103 | 422 | 1,529 | 3,248 | 5,435 |
| write back on eviction (LRU+demote) | 9,872 | 12,916 | 14,535 | 11,934 | 13,562 |
| write back if cheaper (cost-aware) | 118 | 400 | 1,484 | 3,314 | 5,565 |
| evict by known return, write back lazily | 8,692 | 14,067 | 15,534 | 13,302 | 11,113 |
| evict by known return, write back if cheaper | 137 | 349 | 1,434 | 3,255 | 5,556 |
| LRU write-back on eviction + JIT prefetch | 10,497 | 19,640 | 20,225 | 18,475 | 17,702 |
| evict by known return, lazy write-back + JIT prefetch | 11,194 | 17,662 | 22,001 | 18,577 | 17,148 |
| evict by known return, write back if cheaper + JIT prefetch | 137 | 349 | 1,434 | 3,255 | 5,556 |
| … + backlog-aware JIT prefetch | 12,089 | 12,863 | 15,429 | 14,136 | 11,948 |
| LRU write-back on eviction + backlog-aware JIT prefetch | 9,861 | 13,196 | 16,687 | 15,496 | 12,084 |
| offload only under memory pressure, JIT | 90 | 354 | 1,334 | 2,876 | 5,170 |
| under pressure: drop or offload, whichever is cheaper | 352 | 533 | 1,659 | 3,460 | 5,684 |
| offload when up-link idle, JIT | 106 | 345 | 1,378 | 3,120 | 5,344 |
| offload if stall ≥2× round trip, JIT | 90 | 354 | 1,334 | 2,876 | 5,170 |
| every stall: drop or offload, whichever is cheaper | 377 | 561 | 1,631 | 3,375 | 5,577 |
| **best arm** | offload only under memory pressure, JIT: 90 (76 % of LRU’s loss) | offload when up-link idle, JIT: 345 (86 % of LRU’s loss) | offload only under memory pressure, JIT: 1,334 (90 % of LRU’s loss) | offload only under memory pressure, JIT: 2,876 (87 % of LRU’s loss) | offload only under memory pressure, JIT: 5,170 (93 % of LRU’s loss) |

## rtx3090_24g, launch sim, prefill x10, link campus_wan_phoenix

| arm | 3 sess. | 4 sess. | 5 sess. | 6 sess. | 7 sess. | 8 sess. | 12 sess. | 16 sess. | 24 sess. | 32 sess. |
|---|---|---|---|---|---|---|---|---|---|---|
| floor (unbounded device, retain) | – | – | – | – | – | 270 | 431 | 560 | 950 | 1,303 |
| retain (LRU-leaf) | – | – | – | – | – | 118 | 400 | 1,484 | 3,314 | 5,565 |
| retain by known return | – | – | – | – | – | 137 | 349 | 1,434 | 3,255 | 5,556 |
| Belady, trace order (approx.) | – | – | – | – | – | 103 | 422 | 1,529 | 3,248 | 5,435 |
| write back on eviction (LRU+demote) | – | – | – | – | – | 2,885 | 4,336 | 5,523 | 4,488 | 4,718 |
| write back if cheaper (cost-aware) | – | – | – | – | – | 118 | 400 | 1,484 | 3,314 | 5,565 |
| evict by known return, write back lazily | – | – | – | – | – | 2,574 | 3,874 | 5,404 | 4,263 | 4,775 |
| evict by known return, write back if cheaper | – | – | – | – | – | 137 | 349 | 1,434 | 3,255 | 5,556 |
| LRU write-back on eviction + JIT prefetch | – | – | – | – | – | 3,679 | 6,628 | 7,563 | 6,402 | 6,853 |
| evict by known return, lazy write-back + JIT prefetch | – | – | – | – | – | 3,972 | 6,089 | 7,573 | 7,381 | 5,951 |
| evict by known return, write back if cheaper + JIT prefetch | – | – | – | – | – | 137 | 349 | 1,434 | 3,255 | 5,556 |
| … + backlog-aware JIT prefetch | – | – | – | – | – | 3,787 | 4,001 | 5,308 | 5,182 | 5,179 |
| LRU write-back on eviction + backlog-aware JIT prefetch | – | – | – | – | – | 3,469 | 4,588 | 5,640 | 4,949 | 5,179 |
| offload only under memory pressure, JIT | – | – | – | – | – | 159 | 582 | 1,350 | 3,063 | 5,375 |
| under pressure: drop or offload, whichever is cheaper | – | – | – | – | – | 352 | 533 | 1,659 | 3,460 | 5,684 |
| offload when up-link idle, JIT | – | – | – | – | – | 160 | 519 | 1,466 | 3,133 | 5,379 |
| offload if stall ≥2× round trip, JIT | – | – | – | – | – | 159 | 582 | 1,350 | 3,063 | 5,375 |
| every stall: drop or offload, whichever is cheaper | – | – | – | – | – | 377 | 561 | 1,631 | 3,375 | 5,577 |
| **best arm** | – | – | – | – | – | Belady, trace order (approx.): 103 (87 % of LRU’s loss) | retain by known return: 349 (87 % of LRU’s loss) | offload only under memory pressure, JIT: 1,350 (91 % of LRU’s loss) | offload only under memory pressure, JIT: 3,063 (92 % of LRU’s loss) | write back on eviction (LRU+demote): 4,718 (85 % of LRU’s loss) |

## rtx3090_24g, launch sim, prefill x30, link lan_1g

| arm | 8 sess. | 12 sess. | 16 sess. |
|---|---|---|---|
| floor (unbounded device, retain) | – | – | – |
| retain (LRU-leaf) | – | – | – |
| retain by known return | – | – | – |
| Belady, trace order (approx.) | – | – | – |
| write back on eviction (LRU+demote) | – | – | – |
| write back if cheaper (cost-aware) | – | – | – |
| evict by known return, write back lazily | – | – | – |
| evict by known return, write back if cheaper | – | – | – |
| LRU write-back on eviction + JIT prefetch | – | – | – |
| evict by known return, lazy write-back + JIT prefetch | – | – | – |
| evict by known return, write back if cheaper + JIT prefetch | – | – | – |
| … + backlog-aware JIT prefetch | – | – | – |
| LRU write-back on eviction + backlog-aware JIT prefetch | – | – | – |
| offload only under memory pressure, JIT | – | – | – |
| under pressure: drop or offload, whichever is cheaper | – | – | – |
| offload when up-link idle, JIT | – | – | – |
| offload if stall ≥2× round trip, JIT | – | – | – |
| every stall: drop or offload, whichever is cheaper | – | – | – |
| **best arm** | – | – | – |

## rtx3090_24g, launch sim, prefill x30, link umass_dmz

| arm | 8 sess. | 12 sess. | 16 sess. |
|---|---|---|---|
| floor (unbounded device, retain) | – | – | – |
| retain (LRU-leaf) | – | – | – |
| retain by known return | – | – | – |
| Belady, trace order (approx.) | – | – | – |
| write back on eviction (LRU+demote) | – | – | – |
| write back if cheaper (cost-aware) | – | – | – |
| evict by known return, write back lazily | – | – | – |
| evict by known return, write back if cheaper | – | – | – |
| LRU write-back on eviction + JIT prefetch | – | – | – |
| evict by known return, lazy write-back + JIT prefetch | – | – | – |
| evict by known return, write back if cheaper + JIT prefetch | – | – | – |
| … + backlog-aware JIT prefetch | – | – | – |
| LRU write-back on eviction + backlog-aware JIT prefetch | – | – | – |
| offload only under memory pressure, JIT | – | – | – |
| under pressure: drop or offload, whichever is cheaper | – | – | – |
| offload when up-link idle, JIT | – | – | – |
| offload if stall ≥2× round trip, JIT | – | – | – |
| every stall: drop or offload, whichever is cheaper | – | – | – |
| **best arm** | – | – | – |

## rtx3090_24g, launch sim, prefill x30, link broadband_business

| arm | 8 sess. | 12 sess. | 16 sess. |
|---|---|---|---|
| floor (unbounded device, retain) | – | – | – |
| retain (LRU-leaf) | – | – | – |
| retain by known return | – | – | – |
| Belady, trace order (approx.) | – | – | – |
| write back on eviction (LRU+demote) | – | – | – |
| write back if cheaper (cost-aware) | – | – | – |
| evict by known return, write back lazily | – | – | – |
| evict by known return, write back if cheaper | – | – | – |
| LRU write-back on eviction + JIT prefetch | – | – | – |
| evict by known return, lazy write-back + JIT prefetch | – | – | – |
| evict by known return, write back if cheaper + JIT prefetch | – | – | – |
| … + backlog-aware JIT prefetch | – | – | – |
| LRU write-back on eviction + backlog-aware JIT prefetch | – | – | – |
| offload only under memory pressure, JIT | – | – | – |
| under pressure: drop or offload, whichever is cheaper | – | – | – |
| offload when up-link idle, JIT | – | – | – |
| offload if stall ≥2× round trip, JIT | – | – | – |
| every stall: drop or offload, whichever is cheaper | – | – | – |
| **best arm** | – | – | – |

## rtx3090_24g, launch sim, prefill x30, link campus_wan_phoenix

| arm | 4 sess. | 8 sess. | 12 sess. | 16 sess. |
|---|---|---|---|---|
| floor (unbounded device, retain) | – | – | – | – |
| retain (LRU-leaf) | – | – | – | – |
| retain by known return | – | – | – | – |
| Belady, trace order (approx.) | – | – | – | – |
| write back on eviction (LRU+demote) | – | – | – | – |
| write back if cheaper (cost-aware) | – | – | – | – |
| evict by known return, write back lazily | – | – | – | – |
| evict by known return, write back if cheaper | – | – | – | – |
| LRU write-back on eviction + JIT prefetch | – | – | – | – |
| evict by known return, lazy write-back + JIT prefetch | – | – | – | – |
| evict by known return, write back if cheaper + JIT prefetch | – | – | – | – |
| … + backlog-aware JIT prefetch | – | – | – | – |
| LRU write-back on eviction + backlog-aware JIT prefetch | – | – | – | – |
| offload only under memory pressure, JIT | – | – | – | – |
| under pressure: drop or offload, whichever is cheaper | – | – | – | – |
| offload when up-link idle, JIT | – | – | – | – |
| offload if stall ≥2× round trip, JIT | – | – | – | – |
| every stall: drop or offload, whichever is cheaper | – | – | – | – |
| **best arm** | – | – | – | – |

## rtx3090_24g, launch stagger600, prefill x1, link lan_1g

| arm | 8 sess. | 12 sess. | 16 sess. | 24 sess. | 32 sess. |
|---|---|---|---|---|---|
| floor (unbounded device, retain) | 8 | 8 | 8 | 8 | 8 |
| retain (LRU-leaf) | 3 | 7 | 12 | 14 | 15 |
| retain by known return | 2 | 4 | 8 | 9 | 10 |
| Belady, trace order (approx.) | 1 | 2 | 6 | 8 | 8 |
| write back on eviction (LRU+demote) | 42 | 62 | 84 | 99 | 99 |
| write back if cheaper (cost-aware) | 3 | 7 | 12 | 14 | 15 |
| evict by known return, write back lazily | 35 | 44 | 60 | 69 | 72 |
| evict by known return, write back if cheaper | 2 | 4 | 8 | 9 | 10 |
| LRU write-back on eviction + JIT prefetch | 27 | 38 | 45 | 60 | 60 |
| evict by known return, lazy write-back + JIT prefetch | 27 | 31 | 36 | 44 | 47 |
| evict by known return, write back if cheaper + JIT prefetch | 2 | 4 | 8 | 9 | 10 |
| … + backlog-aware JIT prefetch | 27 | 31 | 36 | 44 | 46 |
| LRU write-back on eviction + backlog-aware JIT prefetch | 27 | 38 | 42 | 58 | 61 |
| offload only under memory pressure, JIT | 1 | 2 | 6 | 7 | 9 |
| under pressure: drop or offload, whichever is cheaper | 14 | 20 | 24 | 23 | 25 |
| offload when up-link idle, JIT | 1 | 3 | 6 | 7 | 9 |
| offload if stall ≥2× round trip, JIT | 1 | 3 | 6 | 7 | 9 |
| every stall: drop or offload, whichever is cheaper | 21 | 25 | 29 | 28 | 29 |
| **best arm** | Belady, trace order (approx.): 1 (15 % of LRU’s loss) | Belady, trace order (approx.): 2 (25 % of LRU’s loss) | offload when up-link idle, JIT: 6 (48 % of LRU’s loss) | offload when up-link idle, JIT: 7 (51 % of LRU’s loss) | Belady, trace order (approx.): 8 (56 % of LRU’s loss) |

## rtx3090_24g, launch stagger600, prefill x1, link umass_dmz

| arm | 8 sess. | 12 sess. | 16 sess. | 24 sess. | 32 sess. |
|---|---|---|---|---|---|
| floor (unbounded device, retain) | 8 | 8 | 8 | 8 | 8 |
| retain (LRU-leaf) | 3 | 7 | 12 | 14 | 15 |
| retain by known return | 2 | 4 | 8 | 9 | 10 |
| Belady, trace order (approx.) | 1 | 2 | 6 | 8 | 8 |
| write back on eviction (LRU+demote) | 4 | 6 | 8 | 9 | 9 |
| write back if cheaper (cost-aware) | 6 | 11 | 16 | 19 | 20 |
| evict by known return, write back lazily | 4 | 5 | 6 | 7 | 7 |
| evict by known return, write back if cheaper | 4 | 6 | 11 | 13 | 13 |
| LRU write-back on eviction + JIT prefetch | 3 | 3 | 3 | 3 | 4 |
| evict by known return, lazy write-back + JIT prefetch | 3 | 3 | 3 | 3 | 4 |
| evict by known return, write back if cheaper + JIT prefetch | 7 | 16 | 23 | 26 | 28 |
| … + backlog-aware JIT prefetch | 3 | 3 | 3 | 3 | 4 |
| LRU write-back on eviction + backlog-aware JIT prefetch | 3 | 3 | 3 | 3 | 4 |
| offload only under memory pressure, JIT | 0 | 0 | 1 | 2 | 3 |
| under pressure: drop or offload, whichever is cheaper | 0 | 0 | 1 | 2 | 3 |
| offload when up-link idle, JIT | 0 | 0 | 2 | 3 | 3 |
| offload if stall ≥2× round trip, JIT | 0 | 0 | 2 | 3 | 3 |
| every stall: drop or offload, whichever is cheaper | 0 | 0 | 1 | 2 | 3 |
| **best arm** | offload only under memory pressure, JIT: 0 (0 % of LRU’s loss) | offload only under memory pressure, JIT: 0 (5 % of LRU’s loss) | offload only under memory pressure, JIT: 1 (10 % of LRU’s loss) | offload only under memory pressure, JIT: 2 (17 % of LRU’s loss) | offload only under memory pressure, JIT: 3 (18 % of LRU’s loss) |

## rtx3090_24g, launch stagger600, prefill x1, link broadband_business

| arm | 8 sess. | 12 sess. | 16 sess. | 24 sess. | 32 sess. |
|---|---|---|---|---|---|
| floor (unbounded device, retain) | 8 | 8 | 8 | 8 | 8 |
| retain (LRU-leaf) | 3 | 7 | 12 | 14 | 15 |
| retain by known return | 2 | 4 | 8 | 9 | 10 |
| Belady, trace order (approx.) | 1 | 2 | 6 | 8 | 8 |
| write back on eviction (LRU+demote) | 6,781 | 9,255 | 8,985 | 7,290 | 7,198 |
| write back if cheaper (cost-aware) | 3 | 7 | 12 | 14 | 15 |
| evict by known return, write back lazily | 7,334 | 8,047 | 8,587 | 8,980 | 8,297 |
| evict by known return, write back if cheaper | 2 | 4 | 8 | 9 | 10 |
| LRU write-back on eviction + JIT prefetch | 7,127 | 11,111 | 9,493 | 7,965 | 7,701 |
| evict by known return, lazy write-back + JIT prefetch | 7,813 | 11,692 | 12,865 | 11,937 | 11,551 |
| evict by known return, write back if cheaper + JIT prefetch | 2 | 4 | 8 | 9 | 10 |
| … + backlog-aware JIT prefetch | 7,477 | 11,245 | 11,709 | 9,947 | 8,883 |
| LRU write-back on eviction + backlog-aware JIT prefetch | 6,555 | 9,122 | 8,813 | 7,475 | 8,029 |
| offload only under memory pressure, JIT | 2 | 6 | 12 | 14 | 16 |
| under pressure: drop or offload, whichever is cheaper | 14 | 20 | 24 | 23 | 25 |
| offload when up-link idle, JIT | 2 | 6 | 12 | 14 | 16 |
| offload if stall ≥2× round trip, JIT | 2 | 6 | 12 | 14 | 16 |
| every stall: drop or offload, whichever is cheaper | 21 | 25 | 29 | 28 | 29 |
| **best arm** | Belady, trace order (approx.): 1 (15 % of LRU’s loss) | Belady, trace order (approx.): 2 (25 % of LRU’s loss) | Belady, trace order (approx.): 6 (49 % of LRU’s loss) | Belady, trace order (approx.): 8 (54 % of LRU’s loss) | Belady, trace order (approx.): 8 (56 % of LRU’s loss) |

## rtx3090_24g, launch stagger600, prefill x1, link campus_wan_phoenix

| arm | 3 sess. | 4 sess. | 5 sess. | 6 sess. | 7 sess. | 8 sess. | 12 sess. | 16 sess. | 24 sess. | 32 sess. |
|---|---|---|---|---|---|---|---|---|---|---|
| floor (unbounded device, retain) | – | – | – | – | – | 8 | 8 | 8 | 8 | 8 |
| retain (LRU-leaf) | – | – | – | – | – | 3 | 7 | 12 | 14 | 15 |
| retain by known return | – | – | – | – | – | 2 | 4 | 8 | 9 | 10 |
| Belady, trace order (approx.) | – | – | – | – | – | 1 | 2 | 6 | 8 | 8 |
| write back on eviction (LRU+demote) | – | – | – | – | – | 516 | 1,397 | 2,330 | 2,718 | 2,994 |
| write back if cheaper (cost-aware) | – | – | – | – | – | 3 | 7 | 12 | 14 | 15 |
| evict by known return, write back lazily | – | – | – | – | – | 423 | 1,092 | 2,579 | 2,698 | 3,113 |
| evict by known return, write back if cheaper | – | – | – | – | – | 2 | 4 | 8 | 9 | 10 |
| LRU write-back on eviction + JIT prefetch | – | – | – | – | – | 425 | 2,245 | 4,227 | 3,912 | 3,974 |
| evict by known return, lazy write-back + JIT prefetch | – | – | – | – | – | 325 | 822 | 3,454 | 3,811 | 3,401 |
| evict by known return, write back if cheaper + JIT prefetch | – | – | – | – | – | 2 | 4 | 8 | 9 | 10 |
| … + backlog-aware JIT prefetch | – | – | – | – | – | 491 | 1,677 | 2,912 | 3,053 | 2,935 |
| LRU write-back on eviction + backlog-aware JIT prefetch | – | – | – | – | – | 441 | 1,333 | 2,856 | 3,021 | 2,991 |
| offload only under memory pressure, JIT | – | – | – | – | – | 10 | 46 | 71 | 55 | 54 |
| under pressure: drop or offload, whichever is cheaper | – | – | – | – | – | 14 | 20 | 24 | 23 | 25 |
| offload when up-link idle, JIT | – | – | – | – | – | 10 | 46 | 72 | 55 | 55 |
| offload if stall ≥2× round trip, JIT | – | – | – | – | – | 10 | 46 | 72 | 55 | 55 |
| every stall: drop or offload, whichever is cheaper | – | – | – | – | – | 21 | 25 | 29 | 28 | 29 |
| **best arm** | – | – | – | – | – | Belady, trace order (approx.): 1 (15 % of LRU’s loss) | Belady, trace order (approx.): 2 (25 % of LRU’s loss) | Belady, trace order (approx.): 6 (49 % of LRU’s loss) | Belady, trace order (approx.): 8 (54 % of LRU’s loss) | Belady, trace order (approx.): 8 (56 % of LRU’s loss) |

## rtx3090_24g, launch stagger600, prefill x4, link lan_1g

| arm | 8 sess. | 12 sess. | 16 sess. | 24 sess. | 32 sess. |
|---|---|---|---|---|---|
| floor (unbounded device, retain) | 30 | 30 | 30 | 31 | 31 |
| retain (LRU-leaf) | 16 | 34 | 56 | 66 | 68 |
| retain by known return | 8 | 16 | 35 | 42 | 45 |
| Belady, trace order (approx.) | 2 | 9 | 29 | 40 | 44 |
| write back on eviction (LRU+demote) | 41 | 64 | 84 | 96 | 98 |
| write back if cheaper (cost-aware) | 18 | 37 | 62 | 72 | 74 |
| evict by known return, write back lazily | 35 | 42 | 60 | 73 | 76 |
| evict by known return, write back if cheaper | 10 | 18 | 41 | 48 | 51 |
| LRU write-back on eviction + JIT prefetch | 26 | 35 | 47 | 52 | 54 |
| evict by known return, lazy write-back + JIT prefetch | 26 | 27 | 35 | 50 | 57 |
| evict by known return, write back if cheaper + JIT prefetch | 10 | 20 | 61 | 81 | 99 |
| … + backlog-aware JIT prefetch | 26 | 27 | 35 | 49 | 56 |
| LRU write-back on eviction + backlog-aware JIT prefetch | 26 | 36 | 47 | 52 | 55 |
| offload only under memory pressure, JIT | 1 | 3 | 10 | 13 | 16 |
| under pressure: drop or offload, whichever is cheaper | 30 | 30 | 36 | 40 | 45 |
| offload when up-link idle, JIT | 1 | 4 | 10 | 13 | 15 |
| offload if stall ≥2× round trip, JIT | 1 | 4 | 10 | 13 | 15 |
| every stall: drop or offload, whichever is cheaper | 35 | 33 | 38 | 40 | 44 |
| **best arm** | offload only under memory pressure, JIT: 1 (4 % of LRU’s loss) | offload only under memory pressure, JIT: 3 (8 % of LRU’s loss) | offload when up-link idle, JIT: 10 (18 % of LRU’s loss) | offload only under memory pressure, JIT: 13 (20 % of LRU’s loss) | offload when up-link idle, JIT: 15 (23 % of LRU’s loss) |

## rtx3090_24g, launch stagger600, prefill x4, link umass_dmz

| arm | 8 sess. | 12 sess. | 16 sess. | 24 sess. | 32 sess. |
|---|---|---|---|---|---|
| floor (unbounded device, retain) | 30 | 30 | 30 | 31 | 31 |
| retain (LRU-leaf) | 16 | 34 | 56 | 66 | 68 |
| retain by known return | 8 | 16 | 35 | 42 | 45 |
| Belady, trace order (approx.) | 2 | 9 | 29 | 40 | 44 |
| write back on eviction (LRU+demote) | 4 | 6 | 8 | 9 | 9 |
| write back if cheaper (cost-aware) | 16 | 32 | 54 | 70 | 71 |
| evict by known return, write back lazily | 4 | 5 | 6 | 7 | 8 |
| evict by known return, write back if cheaper | 10 | 17 | 36 | 45 | 49 |
| LRU write-back on eviction + JIT prefetch | 3 | 3 | 3 | 4 | 4 |
| evict by known return, lazy write-back + JIT prefetch | 3 | 3 | 3 | 4 | 4 |
| evict by known return, write back if cheaper + JIT prefetch | 23 | 68 | 97 | 109 | 123 |
| … + backlog-aware JIT prefetch | 3 | 3 | 3 | 4 | 4 |
| LRU write-back on eviction + backlog-aware JIT prefetch | 3 | 3 | 3 | 4 | 4 |
| offload only under memory pressure, JIT | 0 | 1 | 4 | 10 | 10 |
| under pressure: drop or offload, whichever is cheaper | 0 | 1 | 4 | 10 | 10 |
| offload when up-link idle, JIT | 0 | 1 | 6 | 10 | 10 |
| offload if stall ≥2× round trip, JIT | 0 | 1 | 6 | 10 | 10 |
| every stall: drop or offload, whichever is cheaper | 0 | 1 | 4 | 10 | 10 |
| **best arm** | offload only under memory pressure, JIT: 0 (0 % of LRU’s loss) | offload only under memory pressure, JIT: 1 (2 % of LRU’s loss) | evict by known return, lazy write-back + JIT prefetch: 3 (6 % of LRU’s loss) | evict by known return, lazy write-back + JIT prefetch: 4 (5 % of LRU’s loss) | evict by known return, lazy write-back + JIT prefetch: 4 (6 % of LRU’s loss) |

## rtx3090_24g, launch stagger600, prefill x4, link broadband_business

| arm | 8 sess. | 12 sess. | 16 sess. | 24 sess. | 32 sess. |
|---|---|---|---|---|---|
| floor (unbounded device, retain) | 30 | 30 | 30 | 31 | 31 |
| retain (LRU-leaf) | 16 | 34 | 56 | 66 | 68 |
| retain by known return | 8 | 16 | 35 | 42 | 45 |
| Belady, trace order (approx.) | 2 | 9 | 29 | 40 | 44 |
| write back on eviction (LRU+demote) | 6,476 | 8,869 | 9,741 | 8,623 | 8,141 |
| write back if cheaper (cost-aware) | 16 | 34 | 56 | 66 | 68 |
| evict by known return, write back lazily | 5,820 | 10,024 | 11,028 | 9,228 | 8,058 |
| evict by known return, write back if cheaper | 8 | 16 | 35 | 42 | 45 |
| LRU write-back on eviction + JIT prefetch | 6,220 | 7,575 | 12,062 | 11,269 | 10,742 |
| evict by known return, lazy write-back + JIT prefetch | 5,840 | 9,614 | 10,788 | 9,777 | 9,095 |
| evict by known return, write back if cheaper + JIT prefetch | 8 | 16 | 35 | 42 | 45 |
| … + backlog-aware JIT prefetch | 6,426 | 10,961 | 9,468 | 9,239 | 9,331 |
| LRU write-back on eviction + backlog-aware JIT prefetch | 7,918 | 8,998 | 10,032 | 9,484 | 9,296 |
| offload only under memory pressure, JIT | 9 | 25 | 50 | 60 | 64 |
| under pressure: drop or offload, whichever is cheaper | 62 | 86 | 107 | 109 | 115 |
| offload when up-link idle, JIT | 9 | 25 | 50 | 60 | 64 |
| offload if stall ≥2× round trip, JIT | 10 | 26 | 52 | 62 | 68 |
| every stall: drop or offload, whichever is cheaper | 93 | 111 | 127 | 124 | 131 |
| **best arm** | Belady, trace order (approx.): 2 (14 % of LRU’s loss) | Belady, trace order (approx.): 9 (25 % of LRU’s loss) | Belady, trace order (approx.): 29 (51 % of LRU’s loss) | Belady, trace order (approx.): 40 (60 % of LRU’s loss) | Belady, trace order (approx.): 44 (65 % of LRU’s loss) |

## rtx3090_24g, launch stagger600, prefill x4, link campus_wan_phoenix

| arm | 3 sess. | 4 sess. | 5 sess. | 6 sess. | 7 sess. | 8 sess. | 12 sess. | 16 sess. | 24 sess. | 32 sess. |
|---|---|---|---|---|---|---|---|---|---|---|
| floor (unbounded device, retain) | – | – | – | – | – | 30 | 30 | 30 | 31 | 31 |
| retain (LRU-leaf) | – | – | – | – | – | 16 | 34 | 56 | 66 | 68 |
| retain by known return | – | – | – | – | – | 8 | 16 | 35 | 42 | 45 |
| Belady, trace order (approx.) | – | – | – | – | – | 2 | 9 | 29 | 40 | 44 |
| write back on eviction (LRU+demote) | – | – | – | – | – | 519 | 1,502 | 2,617 | 3,023 | 3,378 |
| write back if cheaper (cost-aware) | – | – | – | – | – | 16 | 34 | 56 | 66 | 68 |
| evict by known return, write back lazily | – | – | – | – | – | 480 | 939 | 1,951 | 2,382 | 2,610 |
| evict by known return, write back if cheaper | – | – | – | – | – | 8 | 16 | 35 | 42 | 45 |
| LRU write-back on eviction + JIT prefetch | – | – | – | – | – | 639 | 1,845 | 3,709 | 4,524 | 4,551 |
| evict by known return, lazy write-back + JIT prefetch | – | – | – | – | – | 591 | 1,582 | 3,769 | 4,284 | 3,607 |
| evict by known return, write back if cheaper + JIT prefetch | – | – | – | – | – | 8 | 16 | 35 | 42 | 45 |
| … + backlog-aware JIT prefetch | – | – | – | – | – | 541 | 2,186 | 3,002 | 3,187 | 3,508 |
| LRU write-back on eviction + backlog-aware JIT prefetch | – | – | – | – | – | 455 | 1,625 | 2,997 | 3,206 | 3,368 |
| offload only under memory pressure, JIT | – | – | – | – | – | 9 | 58 | 88 | 108 | 116 |
| under pressure: drop or offload, whichever is cheaper | – | – | – | – | – | 62 | 86 | 107 | 109 | 115 |
| offload when up-link idle, JIT | – | – | – | – | – | 9 | 58 | 89 | 104 | 113 |
| offload if stall ≥2× round trip, JIT | – | – | – | – | – | 9 | 58 | 100 | 89 | 94 |
| every stall: drop or offload, whichever is cheaper | – | – | – | – | – | 93 | 111 | 127 | 124 | 131 |
| **best arm** | – | – | – | – | – | Belady, trace order (approx.): 2 (14 % of LRU’s loss) | Belady, trace order (approx.): 9 (25 % of LRU’s loss) | Belady, trace order (approx.): 29 (51 % of LRU’s loss) | Belady, trace order (approx.): 40 (60 % of LRU’s loss) | Belady, trace order (approx.): 44 (65 % of LRU’s loss) |

## rtx3090_24g, launch stagger600, prefill x10, link lan_1g

| arm | 8 sess. | 12 sess. | 16 sess. | 24 sess. | 32 sess. |
|---|---|---|---|---|---|
| floor (unbounded device, retain) | 74 | 78 | 76 | 84 | 84 |
| retain (LRU-leaf) | 44 | 98 | 211 | 291 | 282 |
| retain by known return | 26 | 38 | 138 | 181 | 180 |
| Belady, trace order (approx.) | 8 | 35 | 141 | 186 | 223 |
| write back on eviction (LRU+demote) | 47 | 64 | 89 | 98 | 99 |
| write back if cheaper (cost-aware) | 74 | 128 | 227 | 318 | 323 |
| evict by known return, write back lazily | 44 | 46 | 69 | 82 | 84 |
| evict by known return, write back if cheaper | 49 | 75 | 186 | 292 | 270 |
| LRU write-back on eviction + JIT prefetch | 33 | 35 | 46 | 55 | 55 |
| evict by known return, lazy write-back + JIT prefetch | 33 | 30 | 42 | 50 | 49 |
| evict by known return, write back if cheaper + JIT prefetch | 108 | 249 | 348 | 439 | 497 |
| … + backlog-aware JIT prefetch | 33 | 30 | 46 | 54 | 56 |
| LRU write-back on eviction + backlog-aware JIT prefetch | 33 | 35 | 50 | 60 | 59 |
| offload only under memory pressure, JIT | 1 | 6 | 36 | 39 | 42 |
| under pressure: drop or offload, whichever is cheaper | 1 | 6 | 45 | 44 | 53 |
| offload when up-link idle, JIT | 1 | 6 | 36 | 40 | 44 |
| offload if stall ≥2× round trip, JIT | 1 | 6 | 36 | 39 | 42 |
| every stall: drop or offload, whichever is cheaper | 1 | 8 | 43 | 56 | 57 |
| **best arm** | offload only under memory pressure, JIT: 1 (3 % of LRU’s loss) | offload only under memory pressure, JIT: 6 (6 % of LRU’s loss) | offload only under memory pressure, JIT: 36 (17 % of LRU’s loss) | offload only under memory pressure, JIT: 39 (13 % of LRU’s loss) | offload only under memory pressure, JIT: 42 (15 % of LRU’s loss) |

## rtx3090_24g, launch stagger600, prefill x10, link umass_dmz

| arm | 8 sess. | 12 sess. | 16 sess. | 24 sess. | 32 sess. |
|---|---|---|---|---|---|
| floor (unbounded device, retain) | 74 | 78 | 76 | 84 | 84 |
| retain (LRU-leaf) | 44 | 98 | 211 | 291 | 282 |
| retain by known return | 26 | 38 | 138 | 181 | 180 |
| Belady, trace order (approx.) | 8 | 35 | 141 | 186 | 223 |
| write back on eviction (LRU+demote) | 4 | 6 | 8 | 8 | 7 |
| write back if cheaper (cost-aware) | 28 | 67 | 178 | 279 | 289 |
| evict by known return, write back lazily | 4 | 4 | 6 | 6 | 6 |
| evict by known return, write back if cheaper | 25 | 33 | 124 | 162 | 159 |
| LRU write-back on eviction + JIT prefetch | 3 | 3 | 3 | 3 | 3 |
| evict by known return, lazy write-back + JIT prefetch | 3 | 3 | 3 | 3 | 3 |
| evict by known return, write back if cheaper + JIT prefetch | 63 | 180 | 299 | 439 | 493 |
| … + backlog-aware JIT prefetch | 3 | 3 | 3 | 3 | 3 |
| LRU write-back on eviction + backlog-aware JIT prefetch | 3 | 3 | 3 | 3 | 3 |
| offload only under memory pressure, JIT | 0 | 9 | 15 | 25 | 31 |
| under pressure: drop or offload, whichever is cheaper | 0 | 9 | 15 | 25 | 31 |
| offload when up-link idle, JIT | 0 | 9 | 19 | 25 | 31 |
| offload if stall ≥2× round trip, JIT | 0 | 9 | 19 | 25 | 31 |
| every stall: drop or offload, whichever is cheaper | 0 | 9 | 15 | 25 | 31 |
| **best arm** | offload only under memory pressure, JIT: 0 (0 % of LRU’s loss) | LRU write-back on eviction + JIT prefetch: 3 (3 % of LRU’s loss) | evict by known return, lazy write-back + JIT prefetch: 3 (1 % of LRU’s loss) | LRU write-back on eviction + JIT prefetch: 3 (1 % of LRU’s loss) | LRU write-back on eviction + JIT prefetch: 3 (1 % of LRU’s loss) |

## rtx3090_24g, launch stagger600, prefill x10, link broadband_business

| arm | 8 sess. | 12 sess. | 16 sess. | 24 sess. | 32 sess. |
|---|---|---|---|---|---|
| floor (unbounded device, retain) | 74 | 78 | 76 | 84 | 84 |
| retain (LRU-leaf) | 44 | 98 | 211 | 291 | 282 |
| retain by known return | 26 | 38 | 138 | 181 | 180 |
| Belady, trace order (approx.) | 8 | 35 | 141 | 186 | 223 |
| write back on eviction (LRU+demote) | 7,902 | 8,460 | 9,000 | 8,640 | 8,539 |
| write back if cheaper (cost-aware) | 44 | 98 | 211 | 291 | 282 |
| evict by known return, write back lazily | 5,855 | 9,575 | 10,188 | 9,141 | 8,171 |
| evict by known return, write back if cheaper | 26 | 38 | 138 | 181 | 180 |
| LRU write-back on eviction + JIT prefetch | 6,570 | 11,842 | 10,811 | 11,567 | 11,258 |
| evict by known return, lazy write-back + JIT prefetch | 8,259 | 12,112 | 14,325 | 13,502 | 12,873 |
| evict by known return, write back if cheaper + JIT prefetch | 26 | 38 | 138 | 181 | 180 |
| … + backlog-aware JIT prefetch | 7,894 | 10,386 | 11,602 | 10,600 | 10,028 |
| LRU write-back on eviction + backlog-aware JIT prefetch | 5,825 | 9,785 | 9,443 | 8,148 | 10,060 |
| offload only under memory pressure, JIT | 20 | 91 | 202 | 266 | 268 |
| under pressure: drop or offload, whichever is cheaper | 183 | 274 | 340 | 406 | 421 |
| offload when up-link idle, JIT | 20 | 92 | 203 | 266 | 270 |
| offload if stall ≥2× round trip, JIT | 22 | 100 | 203 | 267 | 268 |
| every stall: drop or offload, whichever is cheaper | 284 | 327 | 413 | 471 | 499 |
| **best arm** | Belady, trace order (approx.): 8 (18 % of LRU’s loss) | Belady, trace order (approx.): 35 (36 % of LRU’s loss) | retain by known return: 138 (65 % of LRU’s loss) | retain by known return: 181 (62 % of LRU’s loss) | retain by known return: 180 (64 % of LRU’s loss) |

## rtx3090_24g, launch stagger600, prefill x10, link campus_wan_phoenix

| arm | 3 sess. | 4 sess. | 5 sess. | 6 sess. | 7 sess. | 8 sess. | 12 sess. | 16 sess. | 24 sess. | 32 sess. |
|---|---|---|---|---|---|---|---|---|---|---|
| floor (unbounded device, retain) | – | – | – | – | – | 74 | 78 | 76 | 84 | 84 |
| retain (LRU-leaf) | – | – | – | – | – | 44 | 98 | 211 | 291 | 282 |
| retain by known return | – | – | – | – | – | 26 | 38 | 138 | 181 | 180 |
| Belady, trace order (approx.) | – | – | – | – | – | 8 | 35 | 141 | 186 | 223 |
| write back on eviction (LRU+demote) | – | – | – | – | – | 661 | 1,406 | 2,567 | 2,682 | 2,915 |
| write back if cheaper (cost-aware) | – | – | – | – | – | 44 | 98 | 211 | 291 | 282 |
| evict by known return, write back lazily | – | – | – | – | – | 561 | 875 | 2,134 | 2,479 | 2,939 |
| evict by known return, write back if cheaper | – | – | – | – | – | 26 | 38 | 138 | 181 | 180 |
| LRU write-back on eviction + JIT prefetch | – | – | – | – | – | 473 | 1,265 | 4,102 | 4,598 | 4,494 |
| evict by known return, lazy write-back + JIT prefetch | – | – | – | – | – | 436 | 1,643 | 4,125 | 3,701 | 3,677 |
| evict by known return, write back if cheaper + JIT prefetch | – | – | – | – | – | 26 | 38 | 138 | 181 | 180 |
| … + backlog-aware JIT prefetch | – | – | – | – | – | 474 | 1,533 | 2,845 | 2,983 | 3,325 |
| LRU write-back on eviction + backlog-aware JIT prefetch | – | – | – | – | – | 484 | 2,105 | 2,838 | 3,483 | 3,704 |
| offload only under memory pressure, JIT | – | – | – | – | – | 7 | 98 | 195 | 264 | 286 |
| under pressure: drop or offload, whichever is cheaper | – | – | – | – | – | 183 | 274 | 340 | 406 | 421 |
| offload when up-link idle, JIT | – | – | – | – | – | 7 | 101 | 205 | 271 | 289 |
| offload if stall ≥2× round trip, JIT | – | – | – | – | – | 7 | 99 | 198 | 270 | 281 |
| every stall: drop or offload, whichever is cheaper | – | – | – | – | – | 284 | 327 | 413 | 471 | 499 |
| **best arm** | – | – | – | – | – | offload only under memory pressure, JIT: 7 (16 % of LRU’s loss) | Belady, trace order (approx.): 35 (36 % of LRU’s loss) | retain by known return: 138 (65 % of LRU’s loss) | retain by known return: 181 (62 % of LRU’s loss) | retain by known return: 180 (64 % of LRU’s loss) |

## rtx3090_24g, launch stagger600, prefill x30, link lan_1g

| arm | 8 sess. | 12 sess. | 16 sess. |
|---|---|---|---|
| floor (unbounded device, retain) | – | – | – |
| retain (LRU-leaf) | – | – | – |
| retain by known return | – | – | – |
| Belady, trace order (approx.) | – | – | – |
| write back on eviction (LRU+demote) | – | – | – |
| write back if cheaper (cost-aware) | – | – | – |
| evict by known return, write back lazily | – | – | – |
| evict by known return, write back if cheaper | – | – | – |
| LRU write-back on eviction + JIT prefetch | – | – | – |
| evict by known return, lazy write-back + JIT prefetch | – | – | – |
| evict by known return, write back if cheaper + JIT prefetch | – | – | – |
| … + backlog-aware JIT prefetch | – | – | – |
| LRU write-back on eviction + backlog-aware JIT prefetch | – | – | – |
| offload only under memory pressure, JIT | – | – | – |
| under pressure: drop or offload, whichever is cheaper | – | – | – |
| offload when up-link idle, JIT | – | – | – |
| offload if stall ≥2× round trip, JIT | – | – | – |
| every stall: drop or offload, whichever is cheaper | – | – | – |
| **best arm** | – | – | – |

## rtx3090_24g, launch stagger600, prefill x30, link umass_dmz

| arm | 8 sess. | 12 sess. | 16 sess. |
|---|---|---|---|
| floor (unbounded device, retain) | – | – | – |
| retain (LRU-leaf) | – | – | – |
| retain by known return | – | – | – |
| Belady, trace order (approx.) | – | – | – |
| write back on eviction (LRU+demote) | – | – | – |
| write back if cheaper (cost-aware) | – | – | – |
| evict by known return, write back lazily | – | – | – |
| evict by known return, write back if cheaper | – | – | – |
| LRU write-back on eviction + JIT prefetch | – | – | – |
| evict by known return, lazy write-back + JIT prefetch | – | – | – |
| evict by known return, write back if cheaper + JIT prefetch | – | – | – |
| … + backlog-aware JIT prefetch | – | – | – |
| LRU write-back on eviction + backlog-aware JIT prefetch | – | – | – |
| offload only under memory pressure, JIT | – | – | – |
| under pressure: drop or offload, whichever is cheaper | – | – | – |
| offload when up-link idle, JIT | – | – | – |
| offload if stall ≥2× round trip, JIT | – | – | – |
| every stall: drop or offload, whichever is cheaper | – | – | – |
| **best arm** | – | – | – |

## rtx3090_24g, launch stagger600, prefill x30, link broadband_business

| arm | 8 sess. | 12 sess. | 16 sess. |
|---|---|---|---|
| floor (unbounded device, retain) | – | – | – |
| retain (LRU-leaf) | – | – | – |
| retain by known return | – | – | – |
| Belady, trace order (approx.) | – | – | – |
| write back on eviction (LRU+demote) | – | – | – |
| write back if cheaper (cost-aware) | – | – | – |
| evict by known return, write back lazily | – | – | – |
| evict by known return, write back if cheaper | – | – | – |
| LRU write-back on eviction + JIT prefetch | – | – | – |
| evict by known return, lazy write-back + JIT prefetch | – | – | – |
| evict by known return, write back if cheaper + JIT prefetch | – | – | – |
| … + backlog-aware JIT prefetch | – | – | – |
| LRU write-back on eviction + backlog-aware JIT prefetch | – | – | – |
| offload only under memory pressure, JIT | – | – | – |
| under pressure: drop or offload, whichever is cheaper | – | – | – |
| offload when up-link idle, JIT | – | – | – |
| offload if stall ≥2× round trip, JIT | – | – | – |
| every stall: drop or offload, whichever is cheaper | – | – | – |
| **best arm** | – | – | – |

## rtx3090_24g, launch stagger600, prefill x30, link campus_wan_phoenix

| arm | 4 sess. | 8 sess. | 12 sess. | 16 sess. |
|---|---|---|---|---|
| floor (unbounded device, retain) | – | – | – | – |
| retain (LRU-leaf) | – | – | – | – |
| retain by known return | – | – | – | – |
| Belady, trace order (approx.) | – | – | – | – |
| write back on eviction (LRU+demote) | – | – | – | – |
| write back if cheaper (cost-aware) | – | – | – | – |
| evict by known return, write back lazily | – | – | – | – |
| evict by known return, write back if cheaper | – | – | – | – |
| LRU write-back on eviction + JIT prefetch | – | – | – | – |
| evict by known return, lazy write-back + JIT prefetch | – | – | – | – |
| evict by known return, write back if cheaper + JIT prefetch | – | – | – | – |
| … + backlog-aware JIT prefetch | – | – | – | – |
| LRU write-back on eviction + backlog-aware JIT prefetch | – | – | – | – |
| offload only under memory pressure, JIT | – | – | – | – |
| under pressure: drop or offload, whichever is cheaper | – | – | – | – |
| offload when up-link idle, JIT | – | – | – | – |
| offload if stall ≥2× round trip, JIT | – | – | – | – |
| every stall: drop or offload, whichever is cheaper | – | – | – | – |
| **best arm** | – | – | – | – |

## jetson_orin_8g, launch sim, prefill x1, link lan_1g

| arm | 8 sess. | 16 sess. |
|---|---|---|
| floor (unbounded device, retain) | 21 | 42 |
| retain (LRU-leaf) | 20 | 29 |
| retain by known return | 19 | 29 |
| Belady, trace order (approx.) | 17 | 29 |
| write back on eviction (LRU+demote) | 106 | 166 |
| write back if cheaper (cost-aware) | 20 | 29 |
| evict by known return, write back lazily | 98 | 146 |
| evict by known return, write back if cheaper | 19 | 29 |
| LRU write-back on eviction + JIT prefetch | 91 | 180 |
| evict by known return, lazy write-back + JIT prefetch | 67 | 152 |
| evict by known return, write back if cheaper + JIT prefetch | 19 | 29 |
| … + backlog-aware JIT prefetch | 66 | 144 |
| LRU write-back on eviction + backlog-aware JIT prefetch | 87 | 150 |
| offload only under memory pressure, JIT | 12 | 20 |
| under pressure: drop or offload, whichever is cheaper | 23 | 30 |
| offload when up-link idle, JIT | 12 | 21 |
| offload if stall ≥2× round trip, JIT | 12 | 20 |
| every stall: drop or offload, whichever is cheaper | 23 | 31 |
| **best arm** | offload only under memory pressure, JIT: 12 (58 % of LRU’s loss) | offload only under memory pressure, JIT: 20 (69 % of LRU’s loss) |

## jetson_orin_8g, launch sim, prefill x1, link umass_dmz

| arm | 8 sess. | 16 sess. |
|---|---|---|
| floor (unbounded device, retain) | 21 | 42 |
| retain (LRU-leaf) | 20 | 29 |
| retain by known return | 19 | 29 |
| Belady, trace order (approx.) | 17 | 29 |
| write back on eviction (LRU+demote) | 14 | 18 |
| write back if cheaper (cost-aware) | 26 | 35 |
| evict by known return, write back lazily | 13 | 18 |
| evict by known return, write back if cheaper | 25 | 34 |
| LRU write-back on eviction + JIT prefetch | 8 | 11 |
| evict by known return, lazy write-back + JIT prefetch | 8 | 11 |
| evict by known return, write back if cheaper + JIT prefetch | 27 | 35 |
| … + backlog-aware JIT prefetch | 8 | 11 |
| LRU write-back on eviction + backlog-aware JIT prefetch | 8 | 11 |
| offload only under memory pressure, JIT | 4 | 10 |
| under pressure: drop or offload, whichever is cheaper | 4 | 10 |
| offload when up-link idle, JIT | 4 | 10 |
| offload if stall ≥2× round trip, JIT | 4 | 10 |
| every stall: drop or offload, whichever is cheaper | 4 | 10 |
| **best arm** | offload only under memory pressure, JIT: 4 (18 % of LRU’s loss) | every stall: drop or offload, whichever is cheaper: 10 (34 % of LRU’s loss) |

## jetson_orin_8g, launch sim, prefill x1, link broadband_business

| arm | 8 sess. | 16 sess. |
|---|---|---|
| floor (unbounded device, retain) | 21 | 42 |
| retain (LRU-leaf) | 20 | 29 |
| retain by known return | 19 | 29 |
| Belady, trace order (approx.) | 17 | 29 |
| write back on eviction (LRU+demote) | 6,912 | 7,478 |
| write back if cheaper (cost-aware) | 20 | 29 |
| evict by known return, write back lazily | 5,872 | 7,822 |
| evict by known return, write back if cheaper | 19 | 29 |
| LRU write-back on eviction + JIT prefetch | 7,424 | 10,396 |
| evict by known return, lazy write-back + JIT prefetch | 6,078 | 11,645 |
| evict by known return, write back if cheaper + JIT prefetch | 19 | 29 |
| … + backlog-aware JIT prefetch | 7,100 | 8,568 |
| LRU write-back on eviction + backlog-aware JIT prefetch | 7,578 | 7,940 |
| offload only under memory pressure, JIT | 21 | 28 |
| under pressure: drop or offload, whichever is cheaper | 23 | 30 |
| offload when up-link idle, JIT | 21 | 28 |
| offload if stall ≥2× round trip, JIT | 21 | 28 |
| every stall: drop or offload, whichever is cheaper | 23 | 31 |
| **best arm** | Belady, trace order (approx.): 17 (86 % of LRU’s loss) | offload only under memory pressure, JIT: 28 (95 % of LRU’s loss) |

## jetson_orin_8g, launch sim, prefill x1, link campus_wan_phoenix

| arm | 3 sess. | 4 sess. | 5 sess. | 6 sess. | 7 sess. | 8 sess. | 16 sess. |
|---|---|---|---|---|---|---|---|
| floor (unbounded device, retain) | – | – | – | – | – | 21 | 42 |
| retain (LRU-leaf) | – | – | – | – | – | 20 | 29 |
| retain by known return | – | – | – | – | – | 19 | 29 |
| Belady, trace order (approx.) | – | – | – | – | – | 17 | 29 |
| write back on eviction (LRU+demote) | – | – | – | – | – | 2,271 | 3,118 |
| write back if cheaper (cost-aware) | – | – | – | – | – | 20 | 29 |
| evict by known return, write back lazily | – | – | – | – | – | 2,152 | 3,111 |
| evict by known return, write back if cheaper | – | – | – | – | – | 19 | 29 |
| LRU write-back on eviction + JIT prefetch | – | – | – | – | – | 2,599 | 3,953 |
| evict by known return, lazy write-back + JIT prefetch | – | – | – | – | – | 2,622 | 3,953 |
| evict by known return, write back if cheaper + JIT prefetch | – | – | – | – | – | 19 | 29 |
| … + backlog-aware JIT prefetch | – | – | – | – | – | 2,550 | 2,572 |
| LRU write-back on eviction + backlog-aware JIT prefetch | – | – | – | – | – | 2,347 | 2,572 |
| offload only under memory pressure, JIT | – | – | – | – | – | 73 | 111 |
| under pressure: drop or offload, whichever is cheaper | – | – | – | – | – | 23 | 30 |
| offload when up-link idle, JIT | – | – | – | – | – | 73 | 81 |
| offload if stall ≥2× round trip, JIT | – | – | – | – | – | 73 | 111 |
| every stall: drop or offload, whichever is cheaper | – | – | – | – | – | 23 | 31 |
| **best arm** | – | – | – | – | – | Belady, trace order (approx.): 17 (86 % of LRU’s loss) | retain by known return: 29 (97 % of LRU’s loss) |

## jetson_orin_8g, launch sim, prefill x4, link lan_1g

| arm | 8 sess. | 16 sess. |
|---|---|---|
| floor (unbounded device, retain) | 93 | 191 |
| retain (LRU-leaf) | 82 | 179 |
| retain by known return | 80 | 171 |
| Belady, trace order (approx.) | 75 | 179 |
| write back on eviction (LRU+demote) | 112 | 182 |
| write back if cheaper (cost-aware) | 85 | 181 |
| evict by known return, write back lazily | 106 | 172 |
| evict by known return, write back if cheaper | 80 | 171 |
| LRU write-back on eviction + JIT prefetch | 86 | 209 |
| evict by known return, lazy write-back + JIT prefetch | 75 | 208 |
| evict by known return, write back if cheaper + JIT prefetch | 88 | 178 |
| … + backlog-aware JIT prefetch | 85 | 200 |
| LRU write-back on eviction + backlog-aware JIT prefetch | 76 | 215 |
| offload only under memory pressure, JIT | 46 | 96 |
| under pressure: drop or offload, whichever is cheaper | 58 | 136 |
| offload when up-link idle, JIT | 54 | 90 |
| offload if stall ≥2× round trip, JIT | 53 | 96 |
| every stall: drop or offload, whichever is cheaper | 56 | 151 |
| **best arm** | offload only under memory pressure, JIT: 46 (57 % of LRU’s loss) | offload when up-link idle, JIT: 90 (50 % of LRU’s loss) |

## jetson_orin_8g, launch sim, prefill x4, link umass_dmz

| arm | 8 sess. | 16 sess. |
|---|---|---|
| floor (unbounded device, retain) | 93 | 191 |
| retain (LRU-leaf) | 82 | 179 |
| retain by known return | 80 | 171 |
| Belady, trace order (approx.) | 75 | 179 |
| write back on eviction (LRU+demote) | 19 | 38 |
| write back if cheaper (cost-aware) | 83 | 184 |
| evict by known return, write back lazily | 18 | 38 |
| evict by known return, write back if cheaper | 63 | 183 |
| LRU write-back on eviction + JIT prefetch | 12 | 30 |
| evict by known return, lazy write-back + JIT prefetch | 12 | 30 |
| evict by known return, write back if cheaper + JIT prefetch | 107 | 185 |
| … + backlog-aware JIT prefetch | 12 | 30 |
| LRU write-back on eviction + backlog-aware JIT prefetch | 12 | 30 |
| offload only under memory pressure, JIT | 23 | 44 |
| under pressure: drop or offload, whichever is cheaper | 21 | 46 |
| offload when up-link idle, JIT | 23 | 44 |
| offload if stall ≥2× round trip, JIT | 23 | 44 |
| every stall: drop or offload, whichever is cheaper | 26 | 44 |
| **best arm** | LRU write-back on eviction + JIT prefetch: 12 (15 % of LRU’s loss) | LRU write-back on eviction + JIT prefetch: 30 (17 % of LRU’s loss) |

## jetson_orin_8g, launch sim, prefill x4, link broadband_business

| arm | 8 sess. | 16 sess. |
|---|---|---|
| floor (unbounded device, retain) | 93 | 191 |
| retain (LRU-leaf) | 82 | 179 |
| retain by known return | 80 | 171 |
| Belady, trace order (approx.) | 75 | 179 |
| write back on eviction (LRU+demote) | 7,495 | 5,450 |
| write back if cheaper (cost-aware) | 82 | 179 |
| evict by known return, write back lazily | 5,388 | 6,791 |
| evict by known return, write back if cheaper | 80 | 171 |
| LRU write-back on eviction + JIT prefetch | 9,389 | 10,750 |
| evict by known return, lazy write-back + JIT prefetch | 9,786 | 12,010 |
| evict by known return, write back if cheaper + JIT prefetch | 80 | 171 |
| … + backlog-aware JIT prefetch | 9,018 | 9,720 |
| LRU write-back on eviction + backlog-aware JIT prefetch | 8,683 | 7,531 |
| offload only under memory pressure, JIT | 74 | 311 |
| under pressure: drop or offload, whichever is cheaper | 93 | 181 |
| offload when up-link idle, JIT | 76 | 172 |
| offload if stall ≥2× round trip, JIT | 74 | 311 |
| every stall: drop or offload, whichever is cheaper | 98 | 186 |
| **best arm** | offload only under memory pressure, JIT: 74 (90 % of LRU’s loss) | retain by known return: 171 (96 % of LRU’s loss) |

## jetson_orin_8g, launch sim, prefill x4, link campus_wan_phoenix

| arm | 8 sess. | 16 sess. |
|---|---|---|
| floor (unbounded device, retain) | 93 | 191 |
| retain (LRU-leaf) | 82 | 179 |
| retain by known return | 80 | 171 |
| Belady, trace order (approx.) | 75 | 179 |
| write back on eviction (LRU+demote) | 2,131 | 2,560 |
| write back if cheaper (cost-aware) | 82 | 179 |
| evict by known return, write back lazily | 2,081 | 2,566 |
| evict by known return, write back if cheaper | 80 | 171 |
| LRU write-back on eviction + JIT prefetch | 3,339 | 3,645 |
| evict by known return, lazy write-back + JIT prefetch | 3,303 | 3,717 |
| evict by known return, write back if cheaper + JIT prefetch | 80 | 171 |
| … + backlog-aware JIT prefetch | 2,316 | 3,274 |
| LRU write-back on eviction + backlog-aware JIT prefetch | 2,769 | 2,804 |
| offload only under memory pressure, JIT | 122 | 336 |
| under pressure: drop or offload, whichever is cheaper | 93 | 181 |
| offload when up-link idle, JIT | 123 | 183 |
| offload if stall ≥2× round trip, JIT | 123 | 336 |
| every stall: drop or offload, whichever is cheaper | 98 | 186 |
| **best arm** | Belady, trace order (approx.): 75 (91 % of LRU’s loss) | retain by known return: 171 (96 % of LRU’s loss) |

## jetson_orin_8g, launch sim, prefill x10, link lan_1g

| arm | 8 sess. | 16 sess. |
|---|---|---|
| floor (unbounded device, retain) | 270 | 560 |
| retain (LRU-leaf) | 296 | 1,648 |
| retain by known return | 300 | 1,654 |
| Belady, trace order (approx.) | 283 | 1,647 |
| write back on eviction (LRU+demote) | 147 | 391 |
| write back if cheaper (cost-aware) | 380 | 1,613 |
| evict by known return, write back lazily | 138 | 389 |
| evict by known return, write back if cheaper | 344 | 1,605 |
| LRU write-back on eviction + JIT prefetch | 129 | 449 |
| evict by known return, lazy write-back + JIT prefetch | 110 | 444 |
| evict by known return, write back if cheaper + JIT prefetch | 427 | 1,659 |
| … + backlog-aware JIT prefetch | 138 | 453 |
| LRU write-back on eviction + backlog-aware JIT prefetch | 145 | 453 |
| offload only under memory pressure, JIT | 131 | 881 |
| under pressure: drop or offload, whichever is cheaper | 132 | 1,119 |
| offload when up-link idle, JIT | 131 | 875 |
| offload if stall ≥2× round trip, JIT | 131 | 881 |
| every stall: drop or offload, whichever is cheaper | 131 | 927 |
| **best arm** | evict by known return, lazy write-back + JIT prefetch: 110 (37 % of LRU’s loss) | evict by known return, write back lazily: 389 (24 % of LRU’s loss) |

## jetson_orin_8g, launch sim, prefill x10, link umass_dmz

| arm | 8 sess. | 16 sess. |
|---|---|---|
| floor (unbounded device, retain) | 270 | 560 |
| retain (LRU-leaf) | 296 | 1,648 |
| retain by known return | 300 | 1,654 |
| Belady, trace order (approx.) | 283 | 1,647 |
| write back on eviction (LRU+demote) | 56 | 242 |
| write back if cheaper (cost-aware) | 315 | 1,586 |
| evict by known return, write back lazily | 56 | 241 |
| evict by known return, write back if cheaper | 300 | 1,585 |
| LRU write-back on eviction + JIT prefetch | 50 | 231 |
| evict by known return, lazy write-back + JIT prefetch | 50 | 231 |
| evict by known return, write back if cheaper + JIT prefetch | 410 | 1,678 |
| … + backlog-aware JIT prefetch | 50 | 231 |
| LRU write-back on eviction + backlog-aware JIT prefetch | 50 | 231 |
| offload only under memory pressure, JIT | 55 | 340 |
| under pressure: drop or offload, whichever is cheaper | 55 | 363 |
| offload when up-link idle, JIT | 55 | 340 |
| offload if stall ≥2× round trip, JIT | 55 | 340 |
| every stall: drop or offload, whichever is cheaper | 58 | 450 |
| **best arm** | LRU write-back on eviction + JIT prefetch: 50 (17 % of LRU’s loss) | evict by known return, lazy write-back + JIT prefetch: 231 (14 % of LRU’s loss) |

## jetson_orin_8g, launch sim, prefill x10, link broadband_business

| arm | 8 sess. | 16 sess. |
|---|---|---|
| floor (unbounded device, retain) | 270 | 560 |
| retain (LRU-leaf) | 296 | 1,648 |
| retain by known return | 300 | 1,654 |
| Belady, trace order (approx.) | 283 | 1,647 |
| write back on eviction (LRU+demote) | 6,904 | 7,738 |
| write back if cheaper (cost-aware) | 296 | 1,648 |
| evict by known return, write back lazily | 6,503 | 7,498 |
| evict by known return, write back if cheaper | 300 | 1,654 |
| LRU write-back on eviction + JIT prefetch | 6,656 | 10,854 |
| evict by known return, lazy write-back + JIT prefetch | 6,738 | 9,829 |
| evict by known return, write back if cheaper + JIT prefetch | 300 | 1,654 |
| … + backlog-aware JIT prefetch | 8,729 | 7,637 |
| LRU write-back on eviction + backlog-aware JIT prefetch | 8,083 | 7,748 |
| offload only under memory pressure, JIT | 262 | 1,508 |
| under pressure: drop or offload, whichever is cheaper | 407 | 1,661 |
| offload when up-link idle, JIT | 269 | 1,444 |
| offload if stall ≥2× round trip, JIT | 262 | 1,508 |
| every stall: drop or offload, whichever is cheaper | 384 | 1,663 |
| **best arm** | offload only under memory pressure, JIT: 262 (89 % of LRU’s loss) | offload when up-link idle, JIT: 1,444 (88 % of LRU’s loss) |

## jetson_orin_8g, launch sim, prefill x10, link campus_wan_phoenix

| arm | 8 sess. | 16 sess. |
|---|---|---|
| floor (unbounded device, retain) | 270 | 560 |
| retain (LRU-leaf) | 296 | 1,648 |
| retain by known return | 300 | 1,654 |
| Belady, trace order (approx.) | 283 | 1,647 |
| write back on eviction (LRU+demote) | 1,800 | 2,863 |
| write back if cheaper (cost-aware) | 296 | 1,648 |
| evict by known return, write back lazily | 2,024 | 2,820 |
| evict by known return, write back if cheaper | 300 | 1,654 |
| LRU write-back on eviction + JIT prefetch | 3,124 | 4,358 |
| evict by known return, lazy write-back + JIT prefetch | 3,124 | 4,360 |
| evict by known return, write back if cheaper + JIT prefetch | 300 | 1,654 |
| … + backlog-aware JIT prefetch | 2,496 | 2,720 |
| LRU write-back on eviction + backlog-aware JIT prefetch | 2,470 | 2,694 |
| offload only under memory pressure, JIT | 338 | 1,626 |
| under pressure: drop or offload, whichever is cheaper | 407 | 1,661 |
| offload when up-link idle, JIT | 364 | 1,626 |
| offload if stall ≥2× round trip, JIT | 338 | 1,629 |
| every stall: drop or offload, whichever is cheaper | 384 | 1,663 |
| **best arm** | Belady, trace order (approx.): 283 (96 % of LRU’s loss) | offload only under memory pressure, JIT: 1,626 (99 % of LRU’s loss) |

## jetson_orin_8g, launch stagger600, prefill x1, link lan_1g

| arm | 8 sess. | 16 sess. |
|---|---|---|
| floor (unbounded device, retain) | 8 | 8 |
| retain (LRU-leaf) | 11 | 20 |
| retain by known return | 9 | 18 |
| Belady, trace order (approx.) | 8 | 18 |
| write back on eviction (LRU+demote) | 81 | 135 |
| write back if cheaper (cost-aware) | 11 | 20 |
| evict by known return, write back lazily | 70 | 116 |
| evict by known return, write back if cheaper | 9 | 18 |
| LRU write-back on eviction + JIT prefetch | 36 | 85 |
| evict by known return, lazy write-back + JIT prefetch | 32 | 97 |
| evict by known return, write back if cheaper + JIT prefetch | 9 | 18 |
| … + backlog-aware JIT prefetch | 32 | 93 |
| LRU write-back on eviction + backlog-aware JIT prefetch | 36 | 94 |
| offload only under memory pressure, JIT | 2 | 9 |
| under pressure: drop or offload, whichever is cheaper | 16 | 26 |
| offload when up-link idle, JIT | 3 | 10 |
| offload if stall ≥2× round trip, JIT | 3 | 10 |
| every stall: drop or offload, whichever is cheaper | 21 | 29 |
| **best arm** | offload only under memory pressure, JIT: 2 (15 % of LRU’s loss) | offload only under memory pressure, JIT: 9 (44 % of LRU’s loss) |

## jetson_orin_8g, launch stagger600, prefill x1, link umass_dmz

| arm | 8 sess. | 16 sess. |
|---|---|---|
| floor (unbounded device, retain) | 8 | 8 |
| retain (LRU-leaf) | 11 | 20 |
| retain by known return | 9 | 18 |
| Belady, trace order (approx.) | 8 | 18 |
| write back on eviction (LRU+demote) | 8 | 12 |
| write back if cheaper (cost-aware) | 15 | 26 |
| evict by known return, write back lazily | 7 | 11 |
| evict by known return, write back if cheaper | 13 | 23 |
| LRU write-back on eviction + JIT prefetch | 3 | 4 |
| evict by known return, lazy write-back + JIT prefetch | 3 | 4 |
| evict by known return, write back if cheaper + JIT prefetch | 23 | 31 |
| … + backlog-aware JIT prefetch | 3 | 4 |
| LRU write-back on eviction + backlog-aware JIT prefetch | 3 | 4 |
| offload only under memory pressure, JIT | 1 | 3 |
| under pressure: drop or offload, whichever is cheaper | 1 | 3 |
| offload when up-link idle, JIT | 1 | 4 |
| offload if stall ≥2× round trip, JIT | 1 | 4 |
| every stall: drop or offload, whichever is cheaper | 1 | 4 |
| **best arm** | offload only under memory pressure, JIT: 1 (10 % of LRU’s loss) | offload only under memory pressure, JIT: 3 (14 % of LRU’s loss) |

## jetson_orin_8g, launch stagger600, prefill x1, link broadband_business

| arm | 8 sess. | 16 sess. |
|---|---|---|
| floor (unbounded device, retain) | 8 | 8 |
| retain (LRU-leaf) | 11 | 20 |
| retain by known return | 9 | 18 |
| Belady, trace order (approx.) | 8 | 18 |
| write back on eviction (LRU+demote) | 4,774 | 4,929 |
| write back if cheaper (cost-aware) | 11 | 20 |
| evict by known return, write back lazily | 6,562 | 5,185 |
| evict by known return, write back if cheaper | 9 | 18 |
| LRU write-back on eviction + JIT prefetch | 5,400 | 5,791 |
| evict by known return, lazy write-back + JIT prefetch | 5,349 | 6,301 |
| evict by known return, write back if cheaper + JIT prefetch | 9 | 18 |
| … + backlog-aware JIT prefetch | 5,672 | 5,345 |
| LRU write-back on eviction + backlog-aware JIT prefetch | 5,672 | 5,380 |
| offload only under memory pressure, JIT | 9 | 20 |
| under pressure: drop or offload, whichever is cheaper | 16 | 26 |
| offload when up-link idle, JIT | 9 | 20 |
| offload if stall ≥2× round trip, JIT | 10 | 20 |
| every stall: drop or offload, whichever is cheaper | 21 | 29 |
| **best arm** | Belady, trace order (approx.): 8 (76 % of LRU’s loss) | Belady, trace order (approx.): 18 (87 % of LRU’s loss) |

## jetson_orin_8g, launch stagger600, prefill x1, link campus_wan_phoenix

| arm | 3 sess. | 4 sess. | 5 sess. | 6 sess. | 7 sess. | 8 sess. | 16 sess. |
|---|---|---|---|---|---|---|---|
| floor (unbounded device, retain) | – | – | – | – | – | 8 | 8 |
| retain (LRU-leaf) | – | – | – | – | – | 11 | 20 |
| retain by known return | – | – | – | – | – | 9 | 18 |
| Belady, trace order (approx.) | – | – | – | – | – | 8 | 18 |
| write back on eviction (LRU+demote) | – | – | – | – | – | 1,314 | 1,848 |
| write back if cheaper (cost-aware) | – | – | – | – | – | 11 | 20 |
| evict by known return, write back lazily | – | – | – | – | – | 1,317 | 2,112 |
| evict by known return, write back if cheaper | – | – | – | – | – | 9 | 18 |
| LRU write-back on eviction + JIT prefetch | – | – | – | – | – | 1,803 | 2,648 |
| evict by known return, lazy write-back + JIT prefetch | – | – | – | – | – | 1,803 | 2,647 |
| evict by known return, write back if cheaper + JIT prefetch | – | – | – | – | – | 9 | 18 |
| … + backlog-aware JIT prefetch | – | – | – | – | – | 1,686 | 2,428 |
| LRU write-back on eviction + backlog-aware JIT prefetch | – | – | – | – | – | 1,661 | 2,437 |
| offload only under memory pressure, JIT | – | – | – | – | – | 18 | 53 |
| under pressure: drop or offload, whichever is cheaper | – | – | – | – | – | 16 | 26 |
| offload when up-link idle, JIT | – | – | – | – | – | 18 | 42 |
| offload if stall ≥2× round trip, JIT | – | – | – | – | – | 18 | 53 |
| every stall: drop or offload, whichever is cheaper | – | – | – | – | – | 21 | 29 |
| **best arm** | – | – | – | – | – | Belady, trace order (approx.): 8 (76 % of LRU’s loss) | Belady, trace order (approx.): 18 (87 % of LRU’s loss) |

## jetson_orin_8g, launch stagger600, prefill x4, link lan_1g

| arm | 8 sess. | 16 sess. |
|---|---|---|
| floor (unbounded device, retain) | 30 | 30 |
| retain (LRU-leaf) | 50 | 99 |
| retain by known return | 40 | 88 |
| Belady, trace order (approx.) | 35 | 83 |
| write back on eviction (LRU+demote) | 81 | 136 |
| write back if cheaper (cost-aware) | 51 | 103 |
| evict by known return, write back lazily | 77 | 119 |
| evict by known return, write back if cheaper | 44 | 92 |
| LRU write-back on eviction + JIT prefetch | 37 | 95 |
| evict by known return, lazy write-back + JIT prefetch | 35 | 77 |
| evict by known return, write back if cheaper + JIT prefetch | 53 | 107 |
| … + backlog-aware JIT prefetch | 35 | 87 |
| LRU write-back on eviction + backlog-aware JIT prefetch | 37 | 85 |
| offload only under memory pressure, JIT | 3 | 26 |
| under pressure: drop or offload, whichever is cheaper | 41 | 57 |
| offload when up-link idle, JIT | 22 | 56 |
| offload if stall ≥2× round trip, JIT | 22 | 56 |
| every stall: drop or offload, whichever is cheaper | 42 | 56 |
| **best arm** | offload only under memory pressure, JIT: 3 (7 % of LRU’s loss) | offload only under memory pressure, JIT: 26 (27 % of LRU’s loss) |

## jetson_orin_8g, launch stagger600, prefill x4, link umass_dmz

| arm | 8 sess. | 16 sess. |
|---|---|---|
| floor (unbounded device, retain) | 30 | 30 |
| retain (LRU-leaf) | 50 | 99 |
| retain by known return | 40 | 88 |
| Belady, trace order (approx.) | 35 | 83 |
| write back on eviction (LRU+demote) | 9 | 12 |
| write back if cheaper (cost-aware) | 42 | 95 |
| evict by known return, write back lazily | 8 | 12 |
| evict by known return, write back if cheaper | 29 | 84 |
| LRU write-back on eviction + JIT prefetch | 4 | 5 |
| evict by known return, lazy write-back + JIT prefetch | 4 | 5 |
| evict by known return, write back if cheaper + JIT prefetch | 94 | 127 |
| … + backlog-aware JIT prefetch | 4 | 5 |
| LRU write-back on eviction + backlog-aware JIT prefetch | 4 | 5 |
| offload only under memory pressure, JIT | 5 | 16 |
| under pressure: drop or offload, whichever is cheaper | 5 | 16 |
| offload when up-link idle, JIT | 8 | 15 |
| offload if stall ≥2× round trip, JIT | 8 | 15 |
| every stall: drop or offload, whichever is cheaper | 8 | 15 |
| **best arm** | LRU write-back on eviction + JIT prefetch: 4 (8 % of LRU’s loss) | LRU write-back on eviction + JIT prefetch: 5 (5 % of LRU’s loss) |

## jetson_orin_8g, launch stagger600, prefill x4, link broadband_business

| arm | 8 sess. | 16 sess. |
|---|---|---|
| floor (unbounded device, retain) | 30 | 30 |
| retain (LRU-leaf) | 50 | 99 |
| retain by known return | 40 | 88 |
| Belady, trace order (approx.) | 35 | 83 |
| write back on eviction (LRU+demote) | 4,301 | 5,302 |
| write back if cheaper (cost-aware) | 50 | 99 |
| evict by known return, write back lazily | 5,235 | 4,670 |
| evict by known return, write back if cheaper | 40 | 88 |
| LRU write-back on eviction + JIT prefetch | 5,775 | 7,011 |
| evict by known return, lazy write-back + JIT prefetch | 5,359 | 6,553 |
| evict by known return, write back if cheaper + JIT prefetch | 40 | 88 |
| … + backlog-aware JIT prefetch | 5,273 | 5,659 |
| LRU write-back on eviction + backlog-aware JIT prefetch | 4,465 | 4,573 |
| offload only under memory pressure, JIT | 41 | 93 |
| under pressure: drop or offload, whichever is cheaper | 79 | 118 |
| offload when up-link idle, JIT | 41 | 93 |
| offload if stall ≥2× round trip, JIT | 42 | 93 |
| every stall: drop or offload, whichever is cheaper | 94 | 127 |
| **best arm** | Belady, trace order (approx.): 35 (69 % of LRU’s loss) | Belady, trace order (approx.): 83 (84 % of LRU’s loss) |

## jetson_orin_8g, launch stagger600, prefill x4, link campus_wan_phoenix

| arm | 8 sess. | 16 sess. |
|---|---|---|
| floor (unbounded device, retain) | 30 | 30 |
| retain (LRU-leaf) | 50 | 99 |
| retain by known return | 40 | 88 |
| Belady, trace order (approx.) | 35 | 83 |
| write back on eviction (LRU+demote) | 1,293 | 2,132 |
| write back if cheaper (cost-aware) | 50 | 99 |
| evict by known return, write back lazily | 1,325 | 2,364 |
| evict by known return, write back if cheaper | 40 | 88 |
| LRU write-back on eviction + JIT prefetch | 1,907 | 3,262 |
| evict by known return, lazy write-back + JIT prefetch | 2,187 | 2,643 |
| evict by known return, write back if cheaper + JIT prefetch | 40 | 88 |
| … + backlog-aware JIT prefetch | 1,798 | 2,200 |
| LRU write-back on eviction + backlog-aware JIT prefetch | 2,024 | 2,545 |
| offload only under memory pressure, JIT | 42 | 91 |
| under pressure: drop or offload, whichever is cheaper | 79 | 118 |
| offload when up-link idle, JIT | 43 | 91 |
| offload if stall ≥2× round trip, JIT | 43 | 102 |
| every stall: drop or offload, whichever is cheaper | 94 | 127 |
| **best arm** | Belady, trace order (approx.): 35 (69 % of LRU’s loss) | Belady, trace order (approx.): 83 (84 % of LRU’s loss) |

## jetson_orin_8g, launch stagger600, prefill x10, link lan_1g

| arm | 8 sess. | 16 sess. |
|---|---|---|
| floor (unbounded device, retain) | 74 | 76 |
| retain (LRU-leaf) | 158 | 326 |
| retain by known return | 113 | 255 |
| Belady, trace order (approx.) | 118 | 299 |
| write back on eviction (LRU+demote) | 87 | 142 |
| write back if cheaper (cost-aware) | 207 | 362 |
| evict by known return, write back lazily | 81 | 132 |
| evict by known return, write back if cheaper | 181 | 342 |
| LRU write-back on eviction + JIT prefetch | 40 | 106 |
| evict by known return, lazy write-back + JIT prefetch | 40 | 99 |
| evict by known return, write back if cheaper + JIT prefetch | 300 | 439 |
| … + backlog-aware JIT prefetch | 40 | 99 |
| LRU write-back on eviction + backlog-aware JIT prefetch | 39 | 106 |
| offload only under memory pressure, JIT | 36 | 80 |
| under pressure: drop or offload, whichever is cheaper | 15 | 74 |
| offload when up-link idle, JIT | 74 | 158 |
| offload if stall ≥2× round trip, JIT | 74 | 158 |
| every stall: drop or offload, whichever is cheaper | 74 | 158 |
| **best arm** | under pressure: drop or offload, whichever is cheaper: 15 (10 % of LRU’s loss) | under pressure: drop or offload, whichever is cheaper: 74 (23 % of LRU’s loss) |

## jetson_orin_8g, launch stagger600, prefill x10, link umass_dmz

| arm | 8 sess. | 16 sess. |
|---|---|---|
| floor (unbounded device, retain) | 74 | 76 |
| retain (LRU-leaf) | 158 | 326 |
| retain by known return | 113 | 255 |
| Belady, trace order (approx.) | 118 | 299 |
| write back on eviction (LRU+demote) | 10 | 13 |
| write back if cheaper (cost-aware) | 92 | 275 |
| evict by known return, write back lazily | 9 | 11 |
| evict by known return, write back if cheaper | 63 | 268 |
| LRU write-back on eviction + JIT prefetch | 5 | 4 |
| evict by known return, lazy write-back + JIT prefetch | 5 | 4 |
| evict by known return, write back if cheaper + JIT prefetch | 270 | 407 |
| … + backlog-aware JIT prefetch | 5 | 4 |
| LRU write-back on eviction + backlog-aware JIT prefetch | 5 | 4 |
| offload only under memory pressure, JIT | 24 | 34 |
| under pressure: drop or offload, whichever is cheaper | 7 | 28 |
| offload when up-link idle, JIT | 21 | 59 |
| offload if stall ≥2× round trip, JIT | 21 | 59 |
| every stall: drop or offload, whichever is cheaper | 21 | 59 |
| **best arm** | LRU write-back on eviction + JIT prefetch: 5 (3 % of LRU’s loss) | LRU write-back on eviction + JIT prefetch: 4 (1 % of LRU’s loss) |

## jetson_orin_8g, launch stagger600, prefill x10, link broadband_business

| arm | 8 sess. | 16 sess. |
|---|---|---|
| floor (unbounded device, retain) | 74 | 76 |
| retain (LRU-leaf) | 158 | 326 |
| retain by known return | 113 | 255 |
| Belady, trace order (approx.) | 118 | 299 |
| write back on eviction (LRU+demote) | 5,066 | 4,891 |
| write back if cheaper (cost-aware) | 158 | 326 |
| evict by known return, write back lazily | 4,038 | 4,966 |
| evict by known return, write back if cheaper | 113 | 255 |
| LRU write-back on eviction + JIT prefetch | 6,724 | 7,276 |
| evict by known return, lazy write-back + JIT prefetch | 6,007 | 5,544 |
| evict by known return, write back if cheaper + JIT prefetch | 113 | 255 |
| … + backlog-aware JIT prefetch | 5,112 | 6,365 |
| LRU write-back on eviction + backlog-aware JIT prefetch | 5,789 | 6,455 |
| offload only under memory pressure, JIT | 151 | 357 |
| under pressure: drop or offload, whichever is cheaper | 236 | 373 |
| offload when up-link idle, JIT | 153 | 330 |
| offload if stall ≥2× round trip, JIT | 150 | 331 |
| every stall: drop or offload, whichever is cheaper | 286 | 413 |
| **best arm** | retain by known return: 113 (71 % of LRU’s loss) | retain by known return: 255 (78 % of LRU’s loss) |

## jetson_orin_8g, launch stagger600, prefill x10, link campus_wan_phoenix

| arm | 8 sess. | 16 sess. |
|---|---|---|
| floor (unbounded device, retain) | 74 | 76 |
| retain (LRU-leaf) | 158 | 326 |
| retain by known return | 113 | 255 |
| Belady, trace order (approx.) | 118 | 299 |
| write back on eviction (LRU+demote) | 1,621 | 2,171 |
| write back if cheaper (cost-aware) | 158 | 326 |
| evict by known return, write back lazily | 1,537 | 2,016 |
| evict by known return, write back if cheaper | 113 | 255 |
| LRU write-back on eviction + JIT prefetch | 2,033 | 2,819 |
| evict by known return, lazy write-back + JIT prefetch | 1,806 | 3,318 |
| evict by known return, write back if cheaper + JIT prefetch | 113 | 255 |
| … + backlog-aware JIT prefetch | 1,703 | 2,549 |
| LRU write-back on eviction + backlog-aware JIT prefetch | 1,997 | 2,233 |
| offload only under memory pressure, JIT | 160 | 355 |
| under pressure: drop or offload, whichever is cheaper | 236 | 373 |
| offload when up-link idle, JIT | 176 | 362 |
| offload if stall ≥2× round trip, JIT | 176 | 362 |
| every stall: drop or offload, whichever is cheaper | 286 | 413 |
| **best arm** | retain by known return: 113 (71 % of LRU’s loss) | retain by known return: 255 (78 % of LRU’s loss) |