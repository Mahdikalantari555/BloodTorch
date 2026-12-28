# Releasing BloodTorch

## Versioning

BloodTorch uses semantic versioning with pre-1.0 freedom: `0.MINOR.PATCH`.
Minor releases may break API; patch releases must not renumber op codes,
change BTNS1 layout incompatibly, or change documented constants silently.
The Blood toolchain pin is part of the release identity and must be named
in release notes.

## Checklist

1. Confirm the license file exists and matches the maintainer decision.
2. Update `CHANGELOG.md`: move Unreleased entries under the new version
   and date.
3. Bump `version` in `src/package.blood` and the CLI version string in
   `src/main.blood` together.
4. Run `./scripts/test.sh` on a clean checkout.
5. Run `./scripts/bench.sh quick` and attach the report to the release
   notes; run `full` for minor releases.
6. Verify `./bloodtorch example` loss values and record them.
7. Tag `vX.Y.Z` and publish release notes with:
   - Blood toolchain pin;
   - supported platforms actually tested;
   - API/checkpoint compatibility notes;
   - benchmark summary with losses as well as wins;
   - known limitations.
8. After publishing, clone the tag fresh and rerun `scripts/test.sh` from
   the clone. A release that only builds in the maintainer's dirty tree is
   not a release.

## What not to ship

- Binary checkpoints, downloaded datasets, build caches, or benchmark
  reports containing private hostnames/paths.
- A toolchain upgrade bundled silently into a feature release.
- Performance claims without hardware and method.
