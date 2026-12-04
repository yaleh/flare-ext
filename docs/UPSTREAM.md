# Upstream pin and upgrade procedure

## Pin

| item | value |
| --- | --- |
| repository | `https://github.com/jxzhanggg/FLARE.git` |
| remote name | `upstream` |
| upstream default branch | `main` |
| pinned commit | `7c8f76c788a01f9270a3badfd2eeab45a979c44a` (`update readme file`) |
| licence | MIT (Copyright (c) 2026 Jing-Xuan Zhang) |

This published release snapshot contains the upstream tree at the pinned commit
plus the extension layer under `flare_ext/`, `flare_runtime/`, `tools/`,
`tests/` and `docs/`. The upstream files are kept byte-identical to the pin.
The source development workspace keeps a separate `main` at the pin and a
`develop` landing branch; this published repository has no separate `develop`
branch.

## Invariants

1. `git diff <pinned>..HEAD -- flare/ flare_llm/` must stay empty unless a
   change lands an explicit file under `patches/` with a stated reason.
2. The inference runtime imports the pinned sources from **this repository's**
   `flare/` directory by default. It must not depend on a checkout elsewhere on
   the host (`GRID_FLARE_SRC` is an override, not the default).
3. Upstream model mathematics must not be silently rewritten. A required patch
   is a separate change with: the upstream file, the exact hunk, why the pinned
   forward cannot be used otherwise, and a parity reading before/after.

## Upgrade procedure

```bash
git fetch upstream
git log --oneline 7c8f76c788a01f9270a3badfd2eeab45a979c44a..upstream/main
git switch -c upstream-upgrade
git merge upstream/main          # resolve only inside the extension layer
# re-run the synthetic fixed-variant regression and parity tests before merging
python3 -m pytest tests/ -q
```

Do not force-push. Keep upstream file changes in `patches/` with a stated
reason; an upgrade is its own change so the parity evidence stays attributable.
