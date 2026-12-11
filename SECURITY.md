# Security policy

## Reporting a vulnerability

Please do not publish credentials, personal data, model files, or a working
exploit in a public issue. Use GitHub's **Report a vulnerability** action in
the repository's Security tab when private vulnerability reporting is
available. If it is not available, contact the repository owner privately
through the contact information on the GitHub profile and include **Security
report** in the subject. Share only the details needed to reproduce the issue.

Please include the affected release or commit, Windows version, steps to
reproduce, expected and actual behavior, and relevant redacted logs. Remove API
keys, access tokens, usernames, and local path information from logs before
sharing them.

## Supported versions

Security fixes are intended for the latest published release and the current
default branch. Older releases may not receive fixes; update to the latest
release before reporting if it is safe to do so.

## Security notes for users

- Fisalimage is a local desktop application. Its FastAPI service and bundled
  ComfyUI process are intended to bind to loopback, not a network interface.
- Civitai credentials are stored through Windows Credential Manager. Never
  include API keys or `.env` files in bug reports or commits.
- Imported model files and downloaded content should come from sources you
  trust. Model metadata and checksums help validate files but do not guarantee
  that a model is safe or correctly licensed.
- Keep the application and its dependencies up to date. Use provider source
  pages to review the terms for models and other downloaded assets.

This policy describes the intended configuration and does not guarantee that
every release is free of security defects. If you suspect a vulnerability,
please report it privately.
