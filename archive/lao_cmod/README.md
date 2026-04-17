# Archived LAO/CMOD Family

This directory freezes the LAO and completed-chunk-memory family that was explored before the two-lane pivot.

## Why it is archived

- The LAO → CCM/CAM/CRM/CRS → CMOD branch passed infrastructure checks but did not promote on the official 8xH100 lane.
- The active repo surface is now focused on:
  - record-lane adaptive-compression work on top of the causal baseline
  - non-record MDLM scaffolding

## What is preserved here

- Prior implementation code under `archive/lao_cmod/src/`
- Prior tests under `archive/lao_cmod/tests/`
- Result docs and H100 notes under `archive/lao_cmod/docs/`
- One-off scripts and preflight helpers under `archive/lao_cmod/scripts/`

Nothing in this archive is part of the active API surface or default test target.
