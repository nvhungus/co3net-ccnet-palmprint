# Third-party code

| Folder    | Upstream                                | Pinned commit                              | License                      |
| --------- | --------------------------------------- | ------------------------------------------ | ---------------------------- |
| `CO3Net/` | <https://github.com/Zi-YuanYang/CO3Net> | `7ba64943f94328151ce5e22fe853dfdbf53c40cf` | none provided by the authors |
| `CCNet/`  | <https://github.com/Zi-YuanYang/CCNet>  | `9f1d83df48a99267ef69a39b2411dac63270d169` | none provided by the authors |

Both folders are **git submodules**: this repository only stores a pointer
to a fixed upstream commit, not a copy of the code. Because the upstream
repositories have no license, we do not copy their code into `src/` and we
do not edit files inside the submodules.

If the original code needs changes to run (paths, newer PyTorch, ...), keep
each change as a patch in `patches/` and list it below:

| Patch                        | Applies to | Why                                                                                                                                         |
| ---------------------------- | ---------- | ------------------------------------------------------------------------------------------------------------------------------------------- |
| ccnet-worktree-compatibility | CCNet      | Adapt paths for the root project worktree, replace deprecated DataLoader arguments, and use configurable test batch size for low-VRAM GPUs. |

Apply / revert a patch:

```bash
cd third_party/CO3Net
git apply ../patches/<name>.patch     # apply
git apply -R ../patches/<name>.patch  # revert
```
