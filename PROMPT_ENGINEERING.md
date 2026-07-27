# Prompt Engineering Notes

This repo contains 20 prompts that each generated a working, correct numerical-computing
script on the first or second try. That's not an accident — the prompts share a consistent
structure. This document breaks that structure down so it can be reused for other
"spec-to-code" tasks.

## The recurring skeleton

Nearly every `.prompt` file in this repo follows the same shape:

1. **One-line task statement** — what the program does, in plain language.
   > "Write a Python program named kmeanspp.py that implements Lloyd's k-means algorithm
   > with k-means++ initialization..."
2. **Exact I/O contract** — the literal command line invocation, argument order, and file
   formats, e.g. `python3 spectral.py W.csv k output.txt`.
3. **Algorithm steps as a numbered list**, often with explicit math notation
   (`d_i = min_j || x_i – u_j ||²`) instead of prose. This removes ambiguity about *which*
   variant of an algorithm to implement — there are many ways to do PCA or scatter-matrix
   projection, and the prompt pins down exactly one.
4. **Library constraints** — "Use ONLY NumPy" / "Do not use sklearn, pandas, or scipy" appears
   in almost every prompt. This is the single most repeated line in the repo and it exists
   for a reason: without it, models default to calling `sklearn.decomposition.PCA` or
   `sklearn.cluster.KMeans`, which defeats the purpose of a from-scratch implementation.
5. **Determinism requirements** — e.g. `Set random seed = 34 for all randomness` in
   `kmeanspp.prompt` and `spectral.prompt`. Anywhere a randomized algorithm is involved, the
   prompt fixes the seed so outputs are reproducible and gradeable.
6. **Numerical edge cases named explicitly** — "handle small or negative eigenvalues by
   setting them to zero" (`mds.prompt`), "if a row has zero norm, leave it as a zero vector"
   (`pca3.prompt`), "if w_j == 0, assign a large value" (`selection2.prompt`). Floating-point
   failure modes are the most common way generated numerical code silently breaks, so calling
   them out up front avoids a debugging round trip.
7. **Output format lock-down** — "no header," "no prints," "n rows and 2 columns." Since these
   scripts feed into each other (e.g. `graph.py`'s output feeds `ncut.py` and `spectral.py`),
   the prompts are strict about exact shapes and the absence of stray console output that
   would corrupt a piped file.

## Why the between/within-scatter prompts (`scatter1`–`scatter8`) are a good case study

These eight prompts implement closely related but mathematically distinct objectives —
mixture scatter, within-class scatter, between-class scatter, and a regularized
generalized-eigenvalue (Fisher) variant — sometimes picking the *smallest* eigenvalues and
sometimes the *largest*, depending on whether the goal is to minimize or maximize a criterion.
The prompts disambiguate this with one explicit line each time:

- `scatter1.prompt`: "Select the TWO eigenvectors with the SMALLEST eigenvalues."
- `scatter2.prompt`: "Select the TWO eigenvectors with the LARGEST eigenvalues."

Same skeleton, one word changed, completely different (and correct) output. This is a good
illustration of how narrow, incremental prompt variation is often better than one big prompt
trying to cover every case with conditionals.

## `selection3.prompt` — asking for more than code

Most prompts in this repo ask only for code. `selection3.prompt` is the exception — it closes
with:

> "Explain step by step how the code works. Identify any potential issues or improvements.
> Suggest optimizations or best practices for this type of feature selection."

That's a deliberate combination of a **generation prompt** and a **critique prompt** in one
shot, useful when the intent isn't just "give me working code" but "teach me why it works and
where it's fragile."

## Patterns worth reusing elsewhere

- Pin down the **exact command-line signature** before describing behavior — it removes an
  entire class of "which order are the args in?" ambiguity.
- Prefer **numbered algorithmic steps with math notation** over prose descriptions of an
  algorithm; it reads like pseudocode the model can transcribe rather than a problem it has
  to reverse-engineer.
- State **library restrictions as a constraint, not a suggestion** ("Do NOT use sklearn"), and
  repeat it if the prompt is long — models default to the highest-level library available.
- Call out **numerical edge cases by name** (zero-norm rows, zero within-class scatter,
  complex eigenvalues from asymmetric matrices) — these are exactly the cases unit tests would
  catch late; naming them in the prompt catches them early.
- Fix **random seeds explicitly** whenever a stochastic algorithm is involved, so results are
  reproducible across runs and comparable across prompt revisions.
- When scripts must **compose in a pipeline** (graph → ncut / spectral), specify output format
  (delimiter, header presence, printed output) as strictly as you would an API contract.
