# Security policy

## Reporting a vulnerability

Please **do not open a public issue**. Report it privately through GitHub:
**Security → Report a vulnerability** on this repository.

You should get a reply within 7 days. Once a fix is released, you are welcome to be credited in the release notes.

## Scope

handnet runs entirely in the browser and has no backend. Relevant issues include:
- anything that could send camera frames, samples or models off the device
- unsafe handling of imported files (datasets, models)
- supply-chain problems in our dependencies or build
