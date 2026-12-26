# Backlog

Candidates, not commitments. Each needs its own measurement before it is ranked. Re-rank after every round.

## Physics

- Fixed per-step cost: physics took 36 ms at 64 envs against about 128 ms at 2,048 (10 timed steps only). Count
  kernel launches per policy step and time outside kernels.
- Collision: the peg and board are triangle meshes with SDF, 10 collides per policy step. Attribute collision time
  to shape pairs; test closed-form rectangle-in-slot contacts against the recorded contact set.
- One kernel per world for the whole 40-substep policy step (nv 18, dense), as in the reference repo's
  `src/thread_world.cuh`.
- Buffer sizing: `njmax` 2304 to 420 measured +17 to 20% on the state task (in-stack; proposal only).
- Solver iterations actually used per step, against the cap of 100.
- Env count scaling once per-world state is small (reference repo: 16,384 x 8 steps gave 2.3 to 2.6x).

## Render

- Break down the 417 ms: per-camera, per-stage (BVH or raster setup, shading, copies, format conversion).
- Fixed scene: static board and table, moving arm and peg. Check what is rebuilt every frame.
- Frames rendered but not consumed by the policy (frozen-camera configs already skip DINO).

## PPO update

- Split of the 4.1 s: actor forward 1.3 s, backward 2.5 s on the older stack. Re-measure here.
- Minibatch construction and copies; mixed precision (reference repo: 1.25x from BF16 on that part).
