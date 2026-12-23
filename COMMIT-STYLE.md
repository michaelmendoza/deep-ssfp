# Commit message style

```
type(scope): short summary in the imperative

- one-line item per distinct change
- 2–6 items; go longer only when the commit genuinely needs it
```

## Subject line

`type(scope): summary`

- **type** — what kind of change:
  | Type | Use for |
  |---|---|
  | `feat` | new capability or behaviour |
  | `fix` | bug fix |
  | `test` | tests only |
  | `docs` | documentation only |
  | `refactor` | code change with no behaviour change |
  | `chore` | tooling, packaging, CI, gitignore |
- **scope** — the area touched: `dataset`, `dataloader`, `training`,
  `models`, `diffusion`, `recon`, `metrics`, `analysis`, `plot`,
  `notebooks`, `paper`, `deps`. Omit if the change is repo-wide.
- **summary** — imperative mood ("add", not "added"/"adds"), no trailing
  period, ≤ 72 characters. If two types genuinely apply, pick the one a
  reader scanning `git log --oneline` most needs to see.

## Body

- One bullet per distinct change, each a **single line** (≤ 72 chars).
- **2–6 bullets.** Fewer means the subject probably says it all — drop the
  body. More means the commit is probably doing too much — consider
  splitting it before padding the list.
- Bullets state *what changed*; add a parenthetical *why* only when it
  isn't obvious.
- Skip the body entirely for trivial commits (typo, version bump).
- Name files and modules only when they help find the change; details
  belong in the docs the commit updates, not the message.

## Notebooks

Commit a notebook with the code change it belongs to when it shows that
change; use the `notebooks` or `paper` scope for a commit that only reruns
or edits notebooks. Say which experiment changed, not which cells.

## Merges

`Merge <branch>: what it brings`, with the same bullet rules for how the
conflicts were resolved.

## Pull requests

A PR's title is a commit subject.

## Trailers

No trailers. In particular, do not add `Co-Authored-By` lines
(AI-assisted or otherwise) — the message ends after the last bullet.

## Example

```
feat(dataset): split data by subject

- accept one group label per slice, or a number of slices per volume
- keep every slice of a group in the same split
- take scaler statistics from the training data only
- unit tests for ordered and grouped splits
```

A `fix` example with no body (subject says it all):

```
fix(metrics): use the sample's own mask for a 3D segmentation
```
