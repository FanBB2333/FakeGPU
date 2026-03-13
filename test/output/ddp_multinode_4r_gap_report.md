<!-- Redacted historical review copy. Local paths are anonymized. -->
# Step 10 Torch Distributed Smoke Report

- `nproc_per_node`: 4
- `torchrun_exit_code`: 1
- `overall_status`: gap
- `torchrun_log`: `/home/user/repos/fakeGPU/test/output/ddp_multinode_4r_torchrun.log`
- `coordinator_log`: `/home/user/repos/fakeGPU/test/output/ddp_multinode_4r_coordinator.log`

## Missing Rank Reports

- missing ranks: 0, 1, 2, 3

## Torchrun Log Excerpt

- ImportError: /home/user/anaconda3/envs/fakegpu/lib/python3.12/site-packages/torch/lib/libtorch_cuda.so: undefined symbol: ncclCommAbort

## Rank Results

- no per-rank reports were generated

## Gap Summary

- launcher failed before rank reports were written: ImportError: /home/user/anaconda3/envs/fakegpu/lib/python3.12/site-packages/torch/lib/libtorch_cuda.so: undefined symbol: ncclCommAbort
