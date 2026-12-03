# Security Policy

## What counts as a security issue here

This repository is training and inference code plus model loading. A security issue is, for example:

- arbitrary code execution or path traversal when loading a checkpoint, tokenizer or model directory
- unsafe deserialisation (`pickle`) reachable from untrusted input — note that `torch.load` of Olmo-core
  checkpoints is inherently unsafe for untrusted files; the converter restricts what it unpickles, and any gap in
  that is a vulnerability
- a supply-chain problem in the build (a dependency, a GitHub Action, a script that fetches and executes code)
- a credential or token leak in the codebase or its history

**Not** security issues, and better raised as normal issues:

- a model producing offensive or incorrect text (these are base models; see the limitations in the README)
- a model refusing, or failing, to follow instructions
- GPU out-of-memory errors, slow training, or a broken install

## Supported versions

Only the latest release on `main` is supported. Fixes are not backported to older tags.

## Reporting a vulnerability

**Do not open a public issue, and do not post the details in a discussion.**

Report privately through GitHub's private vulnerability reporting:

1. Go to https://github.com/sabeel-sufiyan/Omnizen/security/advisories/new
2. Describe the issue, the affected file or component, and the impact
3. Include a minimal reproduction if you have one

If the advisory form is unavailable, contact the maintainer, **Umaiz Sufiyan**, through
https://github.com/sabeel-sufiyan and ask for a private channel before sending details.

Please include:

- affected version or commit
- the steps to reproduce, or a proof of concept
- what an attacker could achieve
- any suggested fix

## What to expect

- Acknowledgement of the report, and an initial assessment.
- An update when there is something to report, and a decision on a fix and a disclosure date agreed with you.
- Credit in the advisory and the changelog, unless you ask to stay anonymous.

Please give a reasonable window to ship a fix before publishing details.

## Upstream

If the issue is in the models, the architecture code or the training pipeline rather than in this project's
packaging, it may also affect `allenai/olmicro`. Report it to this project first; the maintainer will coordinate
with upstream where appropriate.

## Dependencies

Dependencies are pinned in `pyproject.toml` and `uv.lock`. If you believe a pin pulls in a vulnerable version,
report it the same way — a pin bump is a normal, reviewable change.
