### Write a AGENTS.md file here that describes that I want to use rust-script to run the files in this repo: After every change to the file you must check it with `rust-script --test <file>`. Files that you create should have fast tests to prove that they work.

Purpose
- All Rust files in this folder are intended to be run and tested with rust-script.
- After every change to any file, you must check it with: rust-script --test <file>
- Any file you create must include fast, deterministic tests that prove it works.

How to run
- Run a script: rust-script path/to/file.rs
- Test a script (mandatory after each edit): rust-script --test path/to/file.rs

Rules for agents and contributors
- After every change to a file, immediately run: rust-script --test <file>
- Every new or modified file must have:
  - At least one fast unit test (and optionally doctests)
  - No network calls, no slow I/O, no sleeps; keep total test time sub-second
  - Deterministic behavior (fix seeds if randomness is used)
- Keep dependencies minimal. If needed, declare them inline (see template).
- Prefer small functions with unit tests; keep main thin.
- Do not introduce heavy test frameworks or long-running property tests.
- All test functions must be made public with `pub fn`.
- Do not keep dead code in the files. Remove all dead code.

Common tasks
- Test the current file after editing:
  - rust-script --test my_script.rs
- Run the current file:
  - rust-script my_script.rs
- Test all scripts in the repo (bash):
  - for f in *.rs; do echo "Testing $f"; rust-script --test "$f" || exit 1; done

Notes on dependencies
- Declare dependencies inline via the cargo block at the top of the file.
- Avoid heavy crates for tests; prefer std-based assertions.
- First compile may be slower; subsequent runs use rust-script caching.

Agent checklist (before committing)
- Did you run rust-script --test <file> after your last change?
- Are all tests fast, deterministic, and passing?
- Is logic covered by unit tests (and optionally doctests)?
- Are dependencies minimal and declared in the file?
