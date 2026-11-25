# Ray tracing in this fork: what the title does and what has been built

Status, 2026-11-25: **nothing is lit by ray tracing yet.** Most of the
machinery translates and is unit-tested; it has not yet run end to end in the
game. Everything here is off by default.

## What the title does

The title's indirect light (probes, bounce, reflections) and the
shadows of its lamps and sun are ray traced. Without them, anything the sun
does not hit directly is black: interiors, the shadowed side of a face, rooms
lit only by lamps.

The title does not use a ray-tracing API:

- Traversal is ordinary compute-shader code: a per-thread stack in shared
  memory, and loads through raw 40-bit addresses of title memory.
- The static world's acceleration structures ship pre-built in the title's
  data, in the console GPU's native node format (64-byte nodes: box nodes with
  four children and 16-bit float bounds, 128-byte box nodes with 32-bit float
  bounds, triangle nodes, instance nodes). They are unpacked on the GPU.
- A set of builder programs (from the title's `XboxBvhBuilder.dll`, 52 compute
  programs) builds and refits the dynamic structures on the GPU every frame.
- Only the per-node test is hardware: the instructions
  `image_bvh64_intersect_ray` and `image_bvh_intersect_ray`. One call tests a
  ray against a box node's four children (returning the hit children, nearest
  first) or against a triangle node (returning the intersection's numerator,
  denominator and barycentric numerators).

So mapping this onto the host's own ray tracing (DXR) is not practical: the
layer would have to know the geometry behind structures the title never
describes to it, and the traversal loops live in 64 of the title's own
programs. This fork runs the title's builder and traversal as translated
shaders and emulates the one instruction.

## What this fork adds

1. **The builder programs translate** (49 of 52; all that the title creates in
   the scenes tested). They pass buffer addresses in a spilled parameter table
   rather than in descriptors. Added: the spilled user-data table, root
   unordered-access views (translator and host binding), byte and 16-bit buffer
   accesses, and several control-flow shapes.
2. **Title memory by raw address from shaders.** A directory with one entry per
   64 KiB of title address space leads a shader to the layer's host copy of
   that memory; loads, stores, atomic add/sub and float min/max go through it.
   Before a dispatch the host makes ready the memory its root views and root
   constants name.
3. **The ray test, emulated in DXIL.** Four slab tests and a sorting network
   for box nodes; a watertight ray/triangle test for triangle nodes; both forms
   of the instruction. A plain Rust reference lives in
   `crates/victory-shader/src/bvh.rs`; tests run the emitted DXIL on the GPU
   over 311 ray/node cases and compare with the reference bit for bit.
4. **The trace and shading programs translate** (59 of 64 trace programs, and
   the irradiance-cache shading program). This needed lane masks treated as
   plain numbers on some paths, and exact forms for programs written for
   64-lane waves running on a GPU with 32-lane waves.
5. **A safety rule on the host side.** The builder's stages run only while
   every builder pipeline the title has created has a host pipeline; otherwise
   none run (`VICTORY_BVH_BUILDER=1` asks for it; `VICTORY_BVH_QUARANTINE=1`
   also keeps the builder's stores out of title memory, for a first test). A
   partly working builder wrote garbage bounds into title memory and crashed
   the title.

## Lighting with the builder off (2026-11-25)

With the builder off (the default) the title's traces walked memory that holds
no structure, and every ray hit something: lamp light, bounce light and the
sun's light on interior surfaces were all taken as occluded, and the cell at
the start of the game was black, its lamps lighting nothing (a run with every
node test forced to miss, `VICTORY_BVH_MISS=1`, lit it). The node test now asks
the host whether the structures are built (`USER_BVH_LIVE`: while the builder
runs; `VICTORY_BVH_LIVE=1/0` forces it) and misses otherwise, as against an
empty structure: interiors are lit, without ray-traced shadows or occlusion.
With the builder on, its structures still make every ray hit (the cell black
again): see below.

The shadow-mask trace programs (`shadowmask:CS_TraceShadowRays_*`) translate:
the structure's address they read out of a heap-picked descriptor comes from
the host's per-slot table.

## Known gaps

- With `VICTORY_BVH_BUILDER=1` the builder stayed off in earlier runs: a few of
  its pipelines were refused by the host or did not translate. Offline, on a
  32-lane GPU (`VICTORY_HOST_WAVE=32 victory translate --pipelines
  XboxBvhBuilder.dll`), all 52 builder programs now translate and make host
  pipelines (the last three, prefix sums that read a running total from LDS
  with `v_readfirstlane` inside a loop not every lane runs, needed that read
  taken as one every lane holds alike). Not yet tried in a game run.
- **In a game run with `VICTORY_BVH_BUILDER=1` (2026-11-25):** the builder now
  runs from its first dispatch (its pipelines are made as soon as the title
  creates them; made on the spot at the first dispatch, a first run after a
  translation change held the title long enough for its watchdog to end it).
  With the builder's stores copied back into title memory the title died
  within 30 s every time. The cause: the builder reaches most of its memory
  through pointers it reads out of memory, and a read made before the page has
  a host copy gives zeros (first touch, and every frame once the 1023 copies
  ran out, two seconds in); from those zeros it makes addresses such as
  `0x700000000` (a pointer's high dword with its low dword read as 0) or
  `0x3f800000`, and stores there too. Copied back, that lands in the title's
  own objects; and every such dispatch declared every copy written, so the CPU
  compared ~200 MB a frame (1.4 s frames). Now, while the builder may run,
  stores through raw addresses (and the builder's root-view stores) stay in the
  host copies (`VICTORY_BVH_QUARANTINE`, default 2 then; 0 restores the
  copy-back). The title then ran 5+ minutes into gameplay without a crash.
- **What still keeps the structures wrong:** the builder touches far more
  memory than 1023 copies hold (the vertices of every mesh it builds from, all
  over title memory). `VICTORY_MEMORY_COPIES=16383` lets faults settle to ~10
  pages a frame, but its copies grew to 3100 4-MiB windows (12.5 GB) and the
  process ran out of memory in ~3 minutes. A real fix needs the card to reach
  title memory itself (in place, `inplace.rs`) rather than through copies, and
  fault-free first touches. Diagnostics (diag builds): `VICTORY_BVH_TRACE=<file>`
  (every copy-back while the builder runs), fault lines naming pages and the
  pipelines that touched them, `VICTORY_RAW_BUILDER_ONLY=1`.
- Programs written for 64-lane waves whose LDS traffic between the two 32-lane
  halves of a console wave sits in code only some lanes run now take the
  branches around it as the console wave does and let the two halves meet by
  themselves (a bounded wait on an LDS count, `lower::with_pair_meetings`)
  instead of asking the host for 64-lane waves. `VICTORY_WAVE_PAIRS=0` turns
  this off. Not yet tried in a game run.
- Five shadow-mask trace programs do not translate yet.
- An access to a title page that has no host copy is lost (a read gives zero, a
  store is dropped).
- Not publicly documented, and assumed: the instruction's rounding, the order
  of two boxes entered at the same distance, and the result for a ray exactly
  through an edge.
- Cost on the GPU is unmeasured.

## Where to look

- `crates/victory-shader/src/bvh.rs`: the reference for the node test.
- `crates/victory-shader/src/emit/lower.rs`: the lowering of the two
  instructions and of memory by address (`Lower::memory`).
- `crates/victory-shader/src/resource.rs`: address tracking for descriptors
  and raw addresses.
- `crates/victory-gpu/src/pipeline.rs`, `draw.rs`: the builder rule and the
  host side of root views and title memory.
