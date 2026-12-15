# Reproducing the released experiments

**Use the restored public snapshot for this guide.** From the repository root run `python -B verify_public.py --restore work/registered`, then change to `work/registered/ESM_1`. English translations have different byte hashes and cannot stand in for the frozen files.

## Preserved experiment and release compatibility

The files under `src/memprobe/` and the registration records remain byte-identical to
the recorded experiment. `verify_preregistration.py` verifies those original bytes.
The release tooling added on 2026-11-05 was not preregistered and was not used to
produce the paper's experimental results.

The original configuration digest includes the original computer's workspace.
Consequently, the original `python -m memprobe evaluate ...` refuses a checkout
at another location even when every experimental setting is identical.

Use `python reproduce.py <command> ...` for the main experiment. The launcher
delegates to the original CLI. At evaluation verification only, it presents a
configuration view whose digest uses the workspace recorded in the trusted
registration. Actual input and output paths continue to point to your checkout.
Every other configuration field remains in the digest. The original verifier
still checks registration bytes, implementation files, the environment lock,
the split manifest, and generated prompt hashes. Changes to any of these remain
errors. The launcher reports workspace relocation on standard error.

This is a documented execution adapter, not a claim that the runtime behavior is
identical to the original verifier. No registration hash is rewritten. The
original launcher remains available for inspecting the original behavior.

After regenerating data, check readiness without model loading, scoring,
label access, or changes to the original test-access records:

```bash
python reproduce.py check-freeze --config configs/confirmatory.yaml
```

Additional-experiment scripts retain their original invocation and registration
checks. Their active A1 configurations use `phase: dev`, with independent A1
registration verification. Nothing in the compatibility launcher changes their
hypotheses, statistical decision rules, seeds, or results.

## Install on another computer

Use Python 3.11 in a fresh environment. The original `env/requirements.lock.txt`
is historical evidence; it contains a machine-local editable path and is not a
portable installation recipe. Keep it unchanged.

For data regeneration, figures, and the CPU tests:

```bash
python -m venv .venv
# Activate .venv using the command for your shell.
python -m pip install -r env/requirements-cpu.txt
python -m pip install --no-deps -e .
python -m pytest -m "not lm" tests release_tests
```

`env/constraints-cpu.txt` pins the versions from the original lock, omitting the
local editable path and CUDA-specific Torch/torchvision pins. Constraints pin
packages that are selected for installation; they do not install every package
listed in the historical environment. Torch-dependent tests are skipped if
Torch is absent. The GPU training and collection results are not reproduced by
this CPU check.

For LM training and collection, the recorded build is PyTorch
`2.14.0+cu132`. First obtain that exact build for your platform using the
[official PyTorch installation instructions](https://pytorch.org/get-started/locally/)
or an archived matching wheel. Then install:

```bash
python -m pip install -r env/requirements-lm.txt
python -m pip install --no-deps -e .
```

`env/constraints-lm.txt` retains the recorded CUDA build. If it is unavailable
for your platform, stop rather than silently relaxing the pin. A different
Torch/CUDA stack is a separate reproduction environment and should be recorded
as such. The release does not claim that all historical wheels remain available
or that another hardware stack yields bitwise-identical trained weights.

The installation method follows [pip's constraints documentation](https://pip.pypa.io/en/stable/user_guide/#constraints-files).
The new files are derived installation inputs, not replacements for the
registered lock. Existing-environment tests and a clean installation are distinct
checks; consult the release notes for the checks actually completed.

## Integrity and archives

```bash
python verify_release.py --strict
python verify_preregistration.py
python package_release.py --output ../dist/retained-pairs-code.zip
```

The first command checks the complete distribution manifest, including this
execution adapter, install inputs, release tests, and workflow. It rejects
missing or changed files and unexpected distribution files. Documented rerun
outputs, caches, and Git metadata are excluded from the unexpected-file check.
The package command includes only manifest-listed files plus the manifest;
Git history, local reruns, caches, and `.release_build` are never packaged.
It writes a separate SHA-256 sidecar for the ZIP and refuses to overwrite a
different existing archive. ZIP entry dates and permissions are fixed; compare
archives produced with the same Python/zlib implementation for deterministic
binary output.

The file manifest and its ZIP sidecar establish content identity. They do not
independently establish the historical time of internal preregistration.
