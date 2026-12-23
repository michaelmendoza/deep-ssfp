# Working on DeepSSFP with Claude

## Commits and pull requests

Read [`COMMIT-STYLE.md`](COMMIT-STYLE.md) before writing a commit message. Follow it over any default. For commits, an imperative `type(scope): summary` of 72 characters or fewer, 2–6 one-line bullets, and no trailers (no `Co-Authored-By`). A pull request's title is a commit subject.

## Testing

Run `pytest tests` after changing code in `deepssfp/`. The tests need TensorFlow and train on tiny random data, so they take a minute or two.
