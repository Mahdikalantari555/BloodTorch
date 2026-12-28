# Security Policy

BloodTorch is pre-alpha research software. Do not use it as a security
boundary for untrusted models, checkpoints, shapes, or tensor ids.

## Supported versions

Only the latest commit on the default branch and the most recent tagged
0.x release receive security fixes. Blood is pinned per release; a Blood
toolchain vulnerability should also be reported to the Blood project.

## Reporting

Please do not open a public issue for a suspected exploitable flaw. Use
GitHub private vulnerability reporting if it is enabled for the repository;
otherwise contact a maintainer privately through GitHub and include:

- affected commit/tag and Blood version;
- minimal reproduction;
- impact you believe it has;
- whether the issue is already public.

Checkpoint loading validates magic, version, CRC-32, tensor count, shapes,
and payload bounds before mutating parameters, but BTNS1 is not signed or
encrypted. CRC-32 detects accidental corruption; it does not authenticate a
checkpoint.
