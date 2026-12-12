# Security

- **Third-party lens files** (from `camilablank/workspace-lenses` on Hugging Face) are loaded with
  `torch.load(weights_only=True)`, which refuses pickled code. If a file fails to load, inspect it;
  don't relax the flag. torch is pinned at a version without the known `weights_only` unpickler flaw.
- **Models** load from safetensors with no `trust_remote_code`.
- **No secrets.** The run needs no Hugging Face or GitHub token; the public models and lenses download
  anonymously. Nothing in this repository reads a credential.
- **Model output is data.** Replies are written to JSON and never executed or rendered as HTML.
- **The GPU pod** should hold no secrets, take key-only SSH with no agent forwarding, and be terminated
  when the run ends. Results are copied off the pod and committed from your own machine.
- **Dependencies** are pinned in `requirements.txt`; CI installs only `requirements-test.txt` (numpy and
  pytest). On 12 December 2026, pip-audit 2.7.3 found no known vulnerabilities in either file.

To report a problem, open an issue on this repository.
