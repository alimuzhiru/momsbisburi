# Tuning log, 2026-11-27 (overnight)

Machine: RTX 5060 Ti 16 GB, i7-14700F, 48 GB RAM. Branch `ali-foxhound-work` (PR #6).
Every run: new game, Enter only on the title screen, then no input; 7 minutes in-world (opening cutscenes through the first boat ride).
Numbers are from the runtime's frame lines with more than 3,000 draws a frame. "Dark cells per burst": 10 frames 50 ms apart every ~5 s,
counting 1/576 screen cells that go dark for exactly one frame (one-frame black parts on characters); lower is better. Earlier runs used
a sparser sampling, so compare dark cells only between runs of the same night section.

## Runs

| run | DLSS | extra switches | fps p10 / median / p90 | ms/frame | preparing ms | dark cells per burst | log |
|---|---|---|---|---|---|---|---|
| deser-show (unmeasured flicker) | performance | DESERIALIZE_GFX=1 COMPUTE=1 | 14.3 / **17.7** / 19.7 | 56.7 | 44.7 | — |  |
| n-base | performance | — | 12.9 / **18.8** / 20.6 | 53.3 | 43 | 10.1 | foxhound-20261127-203915.log |
| n-room | performance | VICTORY_CARD_ROOM_FOR_TARGETS_MB = '2048' VICTORY_TEXTURE_ROOM_PERCENT = '85' | 14.8 / **21.7** / 22.7 | 46.1 | 35.8 | 17.7 | foxhound-20261127-204751.log |
| n-roomA-reuse0 | performance | VICTORY_CARD_ROOM_FOR_TARGETS_MB = '2048' VICTORY_TEXTURE_ROOM_PERCENT = '85' VICTORY_BUFFER_REUSE = '0' | 14.6 / **21.8** / 22.8 | 45.9 | 35.6 | 16.9 | foxhound-20261127-205717.log |
| n-roomB-reuse1 | performance | VICTORY_CARD_ROOM_FOR_TARGETS_MB = '2048' VICTORY_TEXTURE_ROOM_PERCENT = '85' | 13.7 / **21.3** / 22.3 | 47.1 | 37.2 | 11.1 | foxhound-20261127-210549.log |
| n-dlaa | dlaa | — | 10.8 / **16.6** / 17.9 | 60.2 | 36 | 9 | foxhound-20261127-211449.log |
| r2-A-old | performance | VICTORY_SEND_WIDE = '0' VICTORY_STEPS_ONE_WALK = '0' | 14.6 / **21.5** / 22.4 | 46.8 | 36.9 | 6.7 | foxhound-20261127-212355.log |
| r2-B-def | performance | — | 14.4 / **21.1** / 22.3 | 47.3 | 37.1 | 11.9 | foxhound-20261127-213229.log |
| r2-C-beside | performance | VICTORY_ASK_BESIDE = '1' | 13.2 / **21.2** / 22.1 | 47.4 | 36.4 | 16.4 | foxhound-20261127-214110.log |
| g-wcnb | performance | VICTORY_WC_NO_BACK = '1' VICTORY_WC_NO_BACK_MIN_KB = '1024' | 16.4 / **23.7** / 24.9 | 42.4 | 31.5 | 5.8 | foxhound-20261127-214936.log |
| g-wcnb-2 | performance | VICTORY_WC_NO_BACK = '1' VICTORY_WC_NO_BACK_MIN_KB = '1024' | 16.3 / **23.8** / 25 | 42.1 | 31.3 | 6.3 | foxhound-20261127-215824.log |
| g-ultra | performance | VICTORY_DLSS_MODE = 'ultraperformance' | 17.7 / **23.7** / 25.1 | 42.4 | 32.8 | 8.1 | foxhound-20261127-220733.log |
| i-ambconst | performance | VICTORY_AMBIENT = 'constant:0.3' | 15.6 / **24.2** / 25.1 | 41.4 | 31.1 | 5.1 | foxhound-20261127-221636.log |
| fg | performance -FrameGen | — | 15.8 / **21.1** / 22.7 | 47.5 | 34.9 | 8.6 | foxhound-20261127-233116.log |
| off-new | off | — | 12.5 / **18.1** / 19 | 55.5 | 30.4 | 6.9 | foxhound-20261127-233956.log |
| r3-A-old | performance | VICTORY_CARD_DIRTY_WIDE = '0' VICTORY_CARD_ONE_SEND = '0' | 16.9 / **23.6** / 25 | 42.4 | 31.7 | 7 | foxhound-20261127-234918.log |
| r3-B-def | performance | — | 16.5 / **23.6** / 24.8 | 42.5 | 31.7 | 7.1 | foxhound-20261127-235749.log |
| seriesS | performance -SeriesS | — | 20.8 / **25.9** / 26.6 | 38.7 | 30 | 4.2 | foxhound-20261128-000731.log |
| seriesS-q | quality -SeriesS | — | 19.3 / **25.7** / 27.1 | 38.9 | 29.8 | 6.2 | foxhound-20261128-001626.log |
| ss-q-wt10 | quality -SeriesS | VICTORY_WIDE_THREADS = '10' | 19.4 / **25.5** / 26.6 | 39.4 | 30.1 | 5.9 | foxhound-20261128-002505.log |
| ss-q-spin | quality -SeriesS | VICTORY_WIDE_SPIN = '200' | 19.3 / **23.7** / 25.1 | 42.3 | 32.7 | 5 | foxhound-20261128-003333.log |
| r4-A-old | quality -SeriesS | VICTORY_CARD_PREJOIN = '0' VICTORY_REFRESH_INLINE = '0' VICTORY_SERVE_POLL_US = '0' | 18.8 / **24.7** / 25.4 | 40.6 | 30.9 | 4.9 | foxhound-20261128-004245.log |
| r4-B-def | quality -SeriesS | — | 19.3 / **25.2** / 26.1 | 39.7 | 30.4 | 6 | foxhound-20261128-005120.log |
| r4-C-slots | quality -SeriesS | VICTORY_SLOTS_BESIDE = '1' | 20.7 / **24.9** / 25.7 | 40.1 | 31.9 | 12.8 | foxhound-20261128-005956.log |
| ss-q-join16 | quality -SeriesS | VICTORY_JOIN_PARTS = '16' | 19.8 / **24.1** / 25.3 | 41.7 | 31.9 | 8 | foxhound-20261128-010855.log |
| ss-q-prio | quality -SeriesS | VICTORY_HELPER_PRIORITY = '1' | 20.1 / **24.9** / 25.9 | 40.2 | 31 | 8.7 | foxhound-20261128-011738.log |
| x-perf-now | performance | — | 14.8 / **21.9** / 23.1 | 45.6 | 35 | 6.6 | foxhound-20261128-012642.log |
| x-perf-r4off | performance | VICTORY_CARD_PREJOIN = '0' VICTORY_REFRESH_INLINE = '0' VICTORY_SERVE_POLL_US = '0' | 14.9 / **22.3** / 23.7 | 45.1 | 34.6 | 8.1 | foxhound-20261128-013527.log |
| r6-B | quality -SeriesS | — | 20.2 / **25.7** / 26.9 | 38.9 | 30.4 | 5.3 | foxhound-20261128-020738.log |
| r6-C-gap1024 | quality -SeriesS | VICTORY_AHEAD_GAP_KB = '1024' | 19.8 / **26** / 27.2 | 38.5 | 29.8 | 6.1 | foxhound-20261128-021616.log |
| r6-D-gap256 | quality -SeriesS | VICTORY_AHEAD_GAP_KB = '256' | 19.5 / **25.2** / 26.6 | 39.6 | 30.9 | 6.9 | foxhound-20261128-022458.log |
| r7-B-mimalloc | quality -SeriesS | — | 20.4 / **27.7** / 28.9 | 36.2 | 27.3 | 8.1 | foxhound-20261128-041935.log |
| r7-C-noalloc | quality -SeriesS | — | 20.3 / **26.1** / 26.9 | 38.4 | 29.6 | 6.6 | foxhound-20261128-042811.log |
| r7-X-perf | performance | — | 16.7 / **25.2** / 26.5 | 39.7 | 28.1 | 7.2 | foxhound-20261128-043721.log |
| r8-B | quality -SeriesS | — | 20.9 / **28.7** / 29.5 | 35.2 | 26.2 | 6.7 | foxhound-20261128-050313.log |
| r9-B | quality -SeriesS | — | 21.5 / **28.2** / 29.7 | 35.4 | 25.6 | 9.2 | foxhound-20261128-051640.log |
| r9-A-off | quality -SeriesS | VICTORY_PRELUDE_BESIDE = '0' | 20 / **28** / 29.5 | 35.8 | 26 | 9.3 | foxhound-20261128-052535.log |
| r10-B | quality -SeriesS | — | 20.9 / **26.6** / 27.7 | 37.5 | 27.9 | 8.9 | foxhound-20261128-053908.log |
| r10-B2 | quality -SeriesS | — | 19 / **28.2** / 29.5 | 35.4 | 25.4 | 7.3 | foxhound-20261128-054750.log |
| sc1 | quality -SeriesS | VICTORY_SUBMIT_CORE = '1' | 20.7 / **26.8** / 28.6 | 37.3 | 26.8 | 22.8 | foxhound-20261128-060149.log |
| sc2 | quality -SeriesS | VICTORY_SUBMIT_CORE = '2' | 19.8 / **27.8** / 29.6 | 36 | 26.1 | 7.9 | foxhound-20261128-061025.log |

## Decisions and notes

- Start of the night: build fa61247 / launcher of 3e929c0 + room-less; DLSS performance.
- VRAM room (2048 MB targets, 85 % textures) adopted: 18.8 -> 21.7/21.8 fps (2ae8fb3).
- Buffer reuse (VICTORY_BUFFER_REUSE, 73259ff): no fps change (21.8 off vs 21.3 on); left on, cheap.
- fps-resident round 2 (SEND_WIDE, STEPS_ONE_WALK): no change (21.5 old vs 21.1 new); ASK_BESIDE=1 21.2, still waits 3 ms -> off.
- VICTORY_WC_NO_BACK=1 MIN_KB=1024 adopted: 23.7 / 23.8 fps, fewest dark cells (5f04c59).
- DLSS ultraperformance: 23.7 fps, softer -> not adopted. DLAA: 16.6 fps -> not adopted.
- VICTORY_AMBIENT=constant:0.3 adopted: 24.2 fps, purple 0.22 % -> 0.06 %, user played it and liked it (863ba4b).
- Deserializer (VICTORY_DESERIALIZE_GFX/COMPUTE=1): 24k pipelines ok, 1 refused, 17.7 fps in an unmeasured run; stays off by default.
- DLSS frame generation (-FrameGen): game fps 21.1 (vs 24.2), ~42 shown; the title's world runs slower below 30 game fps, so not a default. Present call ~6 ms on the presenting thread.
- DLSS off with the new defaults: 18.1 fps median (was 12.2 before room/WC_NO_BACK), GPU-limited (55 ms frame, 30 ms preparing); cleanest image, too slow.
- fps-resident round 3 (CARD_DIRTY_WIDE, CARD_ONE_SEND on; SLOTS_BESIDE off): A 23.6 vs B 23.6 fps, preparing 31.7 both -> no gain. Card clock: our copy lists ~1.33 ms + compares ~1.06 ms of GPU a frame, so GPU time is almost all the title's own passes. Torn fetched pieces median A 7.61 / B 7.35 a frame.
- Series S profile (-SeriesS, DLSS performance): 25.9 fps median, p10 20.8 (best lows so far), 4.2 dark cells a burst; the title's lighter settings and 1080p output, softer image; draws ~the same, so GPU-side relief.
- Series S + DLSS quality: 25.7 fps median, p10 19.3, frame 38.9 ms, preparing 29.8 ms; same speed as performance with a sharper image -> on Series S the frame is CPU-limited.
- Series S quality + VICTORY_WIDE_THREADS=10: 25.5 fps (vs 25.7), refresh wall time unchanged (9.2 ms) -> no gain.
- Critical path (read-only analysis of the Series S quality log): victory-submit busy ~38 of 38.9 ms; the fps line's 'preparing' omits planning ~4.5, sending ~2.1, after-send ~0.5, present ~1. Title waits ~15 ms at presents; card ~74 % busy. Need ~5.5 ms off victory-submit.
- Series S quality + VICTORY_WIDE_SPIN=200: 23.7 fps (vs 25.7) -> worse, spinning workers take cores.
- fps-resident round 4 (REFRESH_INLINE, CARD_PREJOIN, SERVE_POLL_US) on Series S quality: A 24.7 fps / worked 39.1 ms vs B 25.2 fps / worked 38.4 ms -> small gain, kept on.
- + VICTORY_SLOTS_BESIDE=1 (Series S quality): 24.9 fps (vs 25.2), dark cells 12.8 a burst (vs 6.0) -> off.
- VICTORY_JOIN_PARTS=16 (Series S quality): 24.1 fps, worked 40.3 ms -> worse; stays 8.
- VICTORY_HELPER_PRIORITY=1 (Series S quality): 24.9 fps -> no gain. Tunable switches exhausted around 25 fps on Series S; next: profile the submitting thread.
- x-perf-now (21.9) and x-perf-r4off (22.3): both overlapped the fps agent's profiler build (CPU contention) -> not comparable with earlier Series X runs; round 4 on/off equal.
- Profiler build (VICTORY_PROFILE, wt-fps target\prof) crashed after the profile began (0xc0000005 in ntdll); the title's crash reporter tried to upload a minidump to submit.backtrace.io and the runtime blocked it. Sent back to the agent to sample only our threads.
- Profiler build fixed (samples only our threads); profile captured: Series S quality 24.9 fps, submit worked 38.9 ms; sent for analysis (round 6).
- Round 6 (sharded retire queue, prejoin never waited on, sized step lists) on Series S quality: 25.7 fps, worked 37.6 ms (vs 38.4 / 38.9), the slots 0.9 ms (was 2.0) -> kept. Profile analysis: fps-state/prof-analysis.md (refresh end-of-batch waits 2.8 ms, GetWriteWatch kernel 3.6 ms, D3D12 runtime/driver ~6.7 ms, allocator ~3.7 ms).
- VICTORY_AHEAD_GAP_KB (default 8192): 1024 -> 26.0 fps, worked 37.3, write-watch asking 4.1 -> 3.5 ms; 256 -> 25.2 fps, worked 38.3 (no better). 1024 set in the launcher (marginal, consistent kernel-time drop).
- Round 7 (mimalloc global allocator, submit thread waits awake 150 us at batch ends, prelude resets every 8) on Series S quality: 27.7 fps, worked 34.8 ms, frame 36.2 ms (from 26.0 / 37.3). Same code without mimalloc: 26.1 fps / 37.1 ms -> the allocator is ~1.6 fps of it. One 'host memory pressure' warning with mimalloc (available commit ~4 GB), none without; RAM use to watch.
- Round 7 on Series X + DLSS performance: 25.2 fps median (from 23.6-23.8), p10 16.7, worked 38.2 ms.
- Profile 2 (round 7 code, Series S quality, profiler on): 26.8 fps, worked 36.1 ms; sent for round 8.
- Round 8 (VICTORY_SEND_BESIDE: card-copy sends taken out on their own thread; step lists sized once) on Series S quality: 28.7 fps median, p90 29.5, worked 33.7 ms, frame 35.2 ms (from 27.7 / 34.8 / 36.2); taken out 3.1 -> 0.4 ms; torn pieces 6.9 (normal).
- Round 9 (VICTORY_PRELUDE_BESIDE: preludes' D3D12 calls on their own thread): B 28.2 fps / worked 33.9 vs A (=0) 28.0 / 34.5 -> marginal, kept on; dark cells equal (9.2 / 9.3).
- Round 10 (taken lists boxed, merges wait awake): 26.6 fps in one run, 28.2 / worked 34.0 in a repeat -> neutral (run-to-run spread up to ~1.5 fps); kept.
- VICTORY_SUBMIT_CORE=1 (submit thread alone on physical P-core 14, title kept off): 26.8 fps, worked 35.5 ms, dark cells 22.8 -> worse.
- VICTORY_SUBMIT_CORE=2 (only our threads keep off the core): 27.8 fps, worked 34.4 -> neutral. Hyperthread sharing is not the limit; switch stays off.
- End of night: best settings = current launcher defaults + -SeriesS -Dlss quality: ~28.2-28.7 fps median, p10 ~20-21, frame ~35.2-35.4 ms, submitting thread ~33.7-34 ms. Series X + DLSS performance on the same code: 25.2 fps. Remaining ~2 ms per frame needs deeper changes (stale-under-flights merge ~3 ms, forced refreshes ~2.3 ms, prelude planning ~0.6 ms).
