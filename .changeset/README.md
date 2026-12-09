# Changesets

Every pull request that changes the published package adds a changeset:

```bash
pnpm changeset
```

When changesets reach `main`, the Release workflow opens a "chore: release packages" pull request that bumps the version and writes `CHANGELOG.md`. Merging that pull request publishes to npm.
