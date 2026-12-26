# Abstract

*SEMWEFT: Semantic Embedding Maps With Explicit Fiber Terms* studies how a low-dimensional map of a language model's hidden states can separate meanings even when a density has only one peak. SEMWEFT follows a hidden state across token prefixes and decoder layers, estimates where trajectories concentrate, and measures what a one- or two-coordinate chart leaves out. At the final cue, an edit to that omitted fiber component can change the odds of the next token; the recorded experiments report both candidate logits before and after the edit.

This repository carries the authored paper, compact scientific evidence, reproduction scripts, and the installable `semweft` analysis package at version `0.21.0` (release date 2026-12-23). The v0.20.0 archive is recorded on Zenodo under version DOI `10.5281/zenodo.24910334` and concept DOI `10.5281/zenodo.24910333`; version 0.21.0 is a documentation revision that re-rendered the PDF, Word, and portable HTML editions without changing measurements.

This placeholder-free summary is one of six repository-standard sections listed in [config.yaml](../config.yaml). The full paper sources under `docs/manuscript/` retain their authored template tokens resolved by the pinned rendering pipeline documented in [README.md](../README.md).
