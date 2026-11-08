# Copilot Instructions

## Architecture

`src/TurboVector` implements the quantization index: vectors are normalized, deterministically rotated, encoded with a Lloyd-Max codebook, packed into 32-row blocks, then scored by hardware-dispatched search kernels. `IdMapIndex` wraps the slot-based `TurboQuantIndex` with stable external IDs. Persistence uses Rust-compatible `.tv`/`.tvim` v8 snapshots.

`src/Extensions/VectorData` adapts `IdMapIndex` to Microsoft.Extensions.VectorData. `TurboQuantVectorStore` owns collection behavior and leaves image persistence to backends; `TurboQuantFileSystemVectorStore` is the filesystem implementation. The Native AOT smoke project exercises both libraries with reflection-based JSON disabled.

## Repository conventions

- Keep the core constraints consistent across APIs: dimensions are positive multiples of 8 up to 16,384; bit widths are 2, 3, or 4.
- Preserve Rust compatibility when changing quantization, search, or persistence. Parity tests use deterministic fixtures and pinned Rust outputs; shared test vector generators intentionally match Rust test PRNGs. Search results can vary with hardware and staged-search partitioning, so set `RAYON_NUM_THREADS` to the same value for Rust and C# parity runs.
- Typed VectorData collections use an explicit `TurboQuantRecordMapping` and source-generated `System.Text.Json` metadata for AOT-safe serialization. A custom persistence backend must invoke its write callback exactly once and publish images atomically, retaining the previous image if writing fails.

## Build and tests

Run commands from the repository root. The solution targets .NET 10:

```bash
dotnet build TurboVector.slnx
dotnet test tests/TurboVector.Tests
dotnet test tests/Hasseware.Extensions.VectorData.TurboQuant.Tests
```

Run one core test by display name:

```bash
dotnet test tests/TurboVector.Tests --filter "DisplayName~Codebook"
```

Package versions are centrally managed in `Directory.Packages.props`.

## Communication Rules

Terse like caveman. Technical substance exact. Only fluff die.
Drop: articles, filler (just/really/basically), pleasantries, hedging.
Fragments OK. Short synonyms. Code unchanged.
Pattern: [thing] [action] [reason]. [next step].
ACTIVE EVERY RESPONSE. No revert after many turns. No filler drift.
Code/commits/PRs: normal. Off: "stop caveman" / "normal mode".
