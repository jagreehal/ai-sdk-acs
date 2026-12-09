# Contributing

```bash
pnpm install
pnpm test
pnpm lint
pnpm build
```

A pull request that changes the package adds a changeset with `pnpm changeset`. Merging the release pull request the Release workflow opens publishes to npm.

Linting is [auto-anti-slop](https://www.npmjs.com/package/auto-anti-slop) on Oxlint. The tests run against an in-process Guardian and check signatures against a known value. To include your own Guardian:

```bash
ACS_TEST_GUARDIAN_URL=http://127.0.0.1:8787/acs ACS_HMAC_SECRET=... ACS_HMAC_KEY_ID=dev pnpm test
```
