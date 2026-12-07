# Physical Plate experiment rollback

`before.tar.gz` contains the exact UI, stylesheet, Resonance Study renderer, modal surface, and project README from before the Physical Plate experiment. The older Resonance Study is also selectable without restoring anything.

If the experiment is rejected, restore the archive from the repository root and remove these experiment-only files: `frontend/src/physicalPlate.ts`, `frontend/src/physicalPlateModel.ts`, `frontend/tests/physicalPlateModel.test.mjs`, and this rollback directory. This leaves the preceding, uncommitted Resonance Study work in place. The archive does not modify Git history.
