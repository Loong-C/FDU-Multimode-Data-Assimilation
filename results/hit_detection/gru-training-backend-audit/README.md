# Windows CUDA GRU training backend

The installed Windows runtime reproduces a native fail-fast (`0xc0000409`) after normal Python return and the registered atexit callback when a packed CUDA GRU trains with nonzero dropout. A pure PyTorch reproducer needs neither real training data nor the project model. CPU training, CUDA convolution controls, GRU evaluation, zero-dropout GRU training and locally disabling cuDNN for the GRU exit normally. This status alone does not establish a buffer overflow or identify the failing internal component. The historical full-training shell exit code 1 is preserved; its native status was not captured.

`RallyHitNet` now defaults to `gru_training_backend="auto"`. On Windows CUDA, in training mode with nonzero GRU dropout, only the GRU call uses `torch.backends.cudnn.flags(enabled=False)`. Convolutions retain cuDNN, dropout remains 0.2, and CPU/evaluation paths are unchanged. Both training CLIs expose `--gru-training-backend auto|cudnn` and record the requested and effective policy. `cudnn` selects the historical path for controlled reproduction. The runtime setting does not change the model archive format.

The final native subprocess verification records:

- Historical backend, three AdamW steps: `0xc0000409` after normal return, empty stderr.
- Auto backend, the same initial parameters and three AdamW steps: exit 0, finite nonzero gradients, active dropout, cuDNN enabled for convolutions and disabled only inside the GRU.
- Existing raw version-2 and frame version-3 archives, two members each on CPU and CUDA: eight evaluation groups bitwise equal, maximum absolute difference 0. The four CPU training comparisons with reset RNG also match bitwise. Archive bytes are unchanged.
- The ordinary regression suite: 99 tests passed, exit 0.

These synthetic checks do not establish numerical equivalence of the two CUDA training paths. A new real-data baseline must be trained with the same backend as the boundary-negative candidate before comparing their accuracy. No new accuracy or independent-test claim is made here.

`fixed/verification.json` contains final outcomes, commands, native return codes and file hashes. `isolation/` preserves the earlier control rounds, their source snapshots, streams, traces and the documented initial diagnostic script error. The historical findings describe the state before the production fix. `source/` preserves exact source bytes for the final verification; `integrity.json` covers archived evidence. Historical full-training failure records remain in the prior experiment reports.

Reproduce on the affected Windows CUDA environment from the repository root:

```powershell
python -m scripts.validate_hit_training_backend
python -m unittest discover -s scripts -p 'validate_hit_*.py'
```

The driver writes under `data/work/hit_exit_diagnostic/backend-reproduction` and refuses to overwrite this archive. It deliberately requires the old failure to reproduce; a different or repaired runtime may fail that expectation. The ordinary regression suite does not execute this native CUDA diagnostic. No independent test or held-out video was accessed.
