"""Tests for flip-reify-gate-exclude-heavy.sh — drives the script via
subprocess against a throwaway temp git repo standing in for the real
reify checkout (this suite never touches /home/leo/src/reify).

Mirrors scripts/tests/test_restart_orchestrator.py's fake-shim pattern:
`_make_fake_reify_repo` git-inits a temp repo with a fixture
orchestrator.yaml containing a `verify_env:` block (modeled on the real
reify config's comments + existing children), and `_run_script` drives the
script against it via `REIFY_REPO=<repo>`.
"""
from __future__ import annotations

import os
import stat
import subprocess
from pathlib import Path

import pytest
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT

pytestmark = [pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT), pytest.mark.medium]

SCRIPT = Path(__file__).parent.parent / "deploy" / "flip-reify-gate-exclude-heavy.sh"
CONFIG_FILE = "orchestrator.yaml"
KNOB = "REIFY_GATE_EXCLUDE_HEAVY"
KNOB_RUN_ALL = "REIFY_RUN_ALL_EXCLUDE_HOST_INFRA"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _fixture_config(state):
    """Build the fixture orchestrator.yaml text for the given `state`.

    Modeled on the real reify orchestrator.yaml's verify_env: block: a
    couple of pre-existing children plus a hand-written operational
    comment, which the script must preserve untouched.
    """
    if state == "no_verify_env":
        # Malformed/unexpected config: no top-level verify_env: anchor at
        # all. The script must refuse to guess and fail loudly rather than
        # silently reporting success without flipping anything.
        return (
            "concurrent_verify: false\n"
            "\n"
            "other_top_level_key: true\n"
        )

    knob_line = {
        "unflipped": "",
        "flipped": f'  {KNOB_RUN_ALL}: "1"\n  {KNOB}: "1"\n',
        "flipped_zero": f'  {KNOB_RUN_ALL}: "0"\n  {KNOB}: "0"\n',
    }[state]

    return (
        "concurrent_verify: false\n"
        "\n"
        "# Env injected into verify subprocesses (merged on top of os.environ).\n"
        "verify_env:\n"
        f"{knob_line}"
        "  RUSTC_WRAPPER: sccache\n"
        "  # CARGO_INCREMENTAL is required alongside sccache (mutually\n"
        "  # exclusive with incremental compilation).\n"
        '  CARGO_INCREMENTAL: "0"\n'
        "\n"
        "other_top_level_key: true\n"
    )


def _make_fake_reify_repo(tmp_path, *, state="unflipped", failing_precommit=False):
    """git-init a temp repo standing in for the reify checkout, with a
    fixture orchestrator.yaml committed as the initial commit.

    state:
      "unflipped"     - no REIFY_GATE_EXCLUDE_HEAVY key present (default).
      "flipped"       - both REIFY_GATE_EXCLUDE_HEAVY: "1" and
                         REIFY_RUN_ALL_EXCLUDE_HOST_INFRA: "1" already
                         present (is_flipped() requires every knob).
      "flipped_zero"  - both REIFY_GATE_EXCLUDE_HEAVY: "0" and
                         REIFY_RUN_ALL_EXCLUDE_HOST_INFRA: "0" already
                         present (stray/stale values apply must
                         normalize to "1", independently per knob).
      "no_verify_env" - no top-level verify_env: anchor at all (malformed
                         config); apply must fail loudly rather than
                         silently no-op.

    failing_precommit=True installs an executable .git/hooks/pre-commit
    that always exits 1 -- AFTER the initial commit, so only the script's
    own flip commit is subject to it (mirrors the real reify repo's
    main-branch commit gate).

    Returns the repo path.
    """
    repo = tmp_path / "reify"
    repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=repo, check=True)

    (repo / CONFIG_FILE).write_text(_fixture_config(state))

    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "initial"], cwd=repo, check=True)

    if failing_precommit:
        hook = repo / ".git" / "hooks" / "pre-commit"
        hook.write_text("#!/usr/bin/env bash\nexit 1\n")
        hook.chmod(0o755)

    return repo


def _run_script(repo, *args, env=None):
    """Run flip-reify-gate-exclude-heavy.sh with REIFY_REPO=<repo>."""
    full_env = dict(os.environ)
    full_env["REIFY_REPO"] = str(repo)
    if env:
        full_env.update(env)
    return subprocess.run(
        ["bash", str(SCRIPT), *args],
        env=full_env,
        capture_output=True,
        text=True,
        timeout=20,
    )


def _commit_count(repo):
    result = subprocess.run(
        ["git", "-C", str(repo), "rev-list", "--count", "HEAD"],
        capture_output=True, text=True, check=True,
    )
    return int(result.stdout.strip())


def _read_config(repo):
    return (repo / CONFIG_FILE).read_text()


def _head_files(repo):
    result = subprocess.run(
        ["git", "-C", str(repo), "show", "--name-only", "--pretty=format:", "HEAD"],
        capture_output=True, text=True, check=True,
    )
    return result.stdout.split()


# ---------------------------------------------------------------------------
# step-1: RED -- default (apply) mode inserts the knob and commits
# ---------------------------------------------------------------------------

def test_apply_inserts_knob_and_commits(tmp_path):
    """Default (no-arg) apply mode inserts BOTH consolidated knobs as the
    first two children of verify_env: (last-applied knob lands first: GATE
    is applied first, then RUN_ALL is inserted ahead of it), preserves the
    surrounding comments/children, commits the change in the reify repo,
    and exits 0."""
    repo = _make_fake_reify_repo(tmp_path)
    before_commits = _commit_count(repo)

    result = _run_script(repo)

    assert result.returncode == 0, (
        f"Expected exit 0 on a fresh apply; got {result.returncode}\n"
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )

    lines = _read_config(repo).splitlines()
    verify_env_idx = lines.index("verify_env:")
    assert lines[verify_env_idx + 1] == f'  {KNOB_RUN_ALL}: "1"', (
        f"Expected {KNOB_RUN_ALL} as the first child right after "
        f"verify_env: (last-applied knob lands first); "
        f"got: {lines[verify_env_idx:verify_env_idx + 3]!r}"
    )
    assert lines[verify_env_idx + 2] == f'  {KNOB}: "1"', (
        f"Expected {KNOB} as the second child right after verify_env:; "
        f"got: {lines[verify_env_idx:verify_env_idx + 3]!r}"
    )

    config_text = _read_config(repo)
    assert config_text.count(KNOB_RUN_ALL) == 1, (
        f"Expected exactly one occurrence of {KNOB_RUN_ALL}; got "
        f"{config_text.count(KNOB_RUN_ALL)}\nconfig:\n{config_text}"
    )
    assert config_text.count(KNOB) == 1, (
        f"Expected exactly one occurrence of {KNOB}; got "
        f"{config_text.count(KNOB)}\nconfig:\n{config_text}"
    )
    assert "RUSTC_WRAPPER: sccache" in config_text, "pre-existing child dropped"
    assert "CARGO_INCREMENTAL is required alongside sccache" in config_text, (
        "pre-existing comment dropped"
    )
    assert 'CARGO_INCREMENTAL: "0"' in config_text, "pre-existing child dropped"
    assert "other_top_level_key: true" in config_text, "unrelated top-level key dropped"

    after_commits = _commit_count(repo)
    assert after_commits == before_commits + 1, (
        f"Expected exactly one new commit; before={before_commits} after={after_commits}"
    )
    assert CONFIG_FILE in _head_files(repo), (
        f"Expected HEAD to name {CONFIG_FILE}; got {_head_files(repo)!r}"
    )


# ---------------------------------------------------------------------------
# step-3: RED -- idempotency + single-key normalization
# ---------------------------------------------------------------------------

def test_apply_twice_is_idempotent_no_second_commit(tmp_path):
    """Running apply twice on the same repo leaves exactly one knob
    occurrence and creates no second commit."""
    repo = _make_fake_reify_repo(tmp_path)

    first = _run_script(repo)
    assert first.returncode == 0, (
        f"Expected exit 0 on first apply; got {first.returncode}\n"
        f"stdout={first.stdout!r} stderr={first.stderr!r}"
    )
    commits_after_first = _commit_count(repo)

    second = _run_script(repo)
    assert second.returncode == 0, (
        f"Expected exit 0 on second (already-flipped, no-op) apply; got "
        f"{second.returncode}\nstdout={second.stdout!r} stderr={second.stderr!r}"
    )

    config_text = _read_config(repo)
    assert config_text.count(KNOB) == 1, (
        f"Expected exactly one occurrence of {KNOB}; got {config_text.count(KNOB)}\n"
        f"config:\n{config_text}"
    )
    assert config_text.count(KNOB_RUN_ALL) == 1, (
        f"Expected exactly one occurrence of {KNOB_RUN_ALL}; got "
        f"{config_text.count(KNOB_RUN_ALL)}\nconfig:\n{config_text}"
    )
    commits_after_second = _commit_count(repo)
    assert commits_after_second == commits_after_first, (
        f"Expected no new commit on the second (already-flipped) run; "
        f"before={commits_after_first} after={commits_after_second}"
    )


def test_apply_normalizes_stray_zero_value_to_single_key(tmp_path):
    """A pre-existing "0" value is normalized to "1" with no duplicate
    key, for BOTH REIFY_GATE_EXCLUDE_HEAVY and
    REIFY_RUN_ALL_EXCLUDE_HOST_INFRA -- each knob is normalized by its
    own apply_knob pass, so both must be covered rather than just the
    GATE knob."""
    repo = _make_fake_reify_repo(tmp_path, state="flipped_zero")

    result = _run_script(repo)

    assert result.returncode == 0, (
        f"Expected exit 0; got {result.returncode}\n"
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    config_text = _read_config(repo)
    for knob in (KNOB, KNOB_RUN_ALL):
        assert config_text.count(knob) == 1, (
            f"Expected exactly one occurrence of {knob} after normalization; "
            f"got {config_text.count(knob)}\nconfig:\n{config_text}"
        )
        assert f'{knob}: "1"' in config_text, (
            f"Expected the stray \"0\" value for {knob} normalized to \"1\"; "
            f"config:\n{config_text}"
        )
        assert f'{knob}: "0"' not in config_text, (
            f"Expected no stray \"0\" value remaining for {knob}; config:\n{config_text}"
        )


# ---------------------------------------------------------------------------
# step-5: RED -- --check / --dry-run mode
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("flag", ["--check", "--dry-run"])
def test_check_mode_prints_diff_without_mutating(tmp_path, flag):
    """--check (and its --dry-run alias) on an unflipped config prints the
    intended one-line diff, exits 0, and leaves the repo untouched."""
    repo = _make_fake_reify_repo(tmp_path)
    before_config = _read_config(repo)
    before_commits = _commit_count(repo)

    result = _run_script(repo, flag)

    assert result.returncode == 0, (
        f"Expected exit 0 for {flag}; got {result.returncode}\n"
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    assert "+" in result.stdout and KNOB in result.stdout and '"1"' in result.stdout, (
        f"Expected a '+'-prefixed line naming {KNOB} with value \"1\" in stdout; "
        f"got: {result.stdout!r}"
    )
    assert "verify_env" in result.stdout, (
        f"Expected the intended diff to reference verify_env; got: {result.stdout!r}"
    )

    assert _read_config(repo) == before_config, f"{flag} must not mutate orchestrator.yaml"
    assert _commit_count(repo) == before_commits, f"{flag} must not create a commit"


# ---------------------------------------------------------------------------
# step-7: RED -- config-reload seam fires only on a real flip
# ---------------------------------------------------------------------------

RELOAD_MARKER = "flip-reify-gate: config-reload signal emitted"


def test_reload_marker_emitted_only_on_real_apply(tmp_path):
    """The reload signal fires on a genuine flip, not on --check, and not
    on an already-flipped no-op apply."""
    repo = _make_fake_reify_repo(tmp_path)

    applied = _run_script(repo)
    assert applied.returncode == 0, (
        f"Expected exit 0 on real apply; got {applied.returncode}\n"
        f"stdout={applied.stdout!r} stderr={applied.stderr!r}"
    )
    assert RELOAD_MARKER in applied.stdout, (
        f"Expected the reload marker on a real apply; got: {applied.stdout!r}"
    )

    check_base = tmp_path / "check"
    check_base.mkdir()
    check_repo = _make_fake_reify_repo(check_base)
    checked = _run_script(check_repo, "--check")
    assert checked.returncode == 0
    assert RELOAD_MARKER not in checked.stdout, (
        f"--check must not emit the reload marker; got: {checked.stdout!r}"
    )

    noop = _run_script(repo)
    assert noop.returncode == 0, (
        f"Expected exit 0 on already-flipped no-op apply; got {noop.returncode}\n"
        f"stdout={noop.stdout!r} stderr={noop.stderr!r}"
    )
    assert RELOAD_MARKER not in noop.stdout, (
        f"An already-flipped no-op apply must not emit the reload marker; "
        f"got: {noop.stdout!r}"
    )


# ---------------------------------------------------------------------------
# step-9: RED -- commit must bypass a failing reify pre-commit hook
# ---------------------------------------------------------------------------

def test_apply_commits_despite_failing_precommit_hook(tmp_path):
    """The flip commit must bypass reify's pre-commit hook (--no-verify),
    mirroring the real repo's main-branch commit gate."""
    repo = _make_fake_reify_repo(tmp_path, failing_precommit=True)
    before_commits = _commit_count(repo)

    result = _run_script(repo)

    assert result.returncode == 0, (
        f"Expected exit 0 despite a failing pre-commit hook; got {result.returncode}\n"
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    after_commits = _commit_count(repo)
    assert after_commits == before_commits + 1, (
        f"Expected the flip commit to succeed despite a failing pre-commit "
        f"hook; before={before_commits} after={after_commits}"
    )


# ---------------------------------------------------------------------------
# step-11: RED -- unknown-argument rejection
# ---------------------------------------------------------------------------

def test_rejects_unknown_argument(tmp_path):
    """An unrecognized argument exits non-zero, errors to stderr, and
    performs no edit/commit -- guards against silently widening the
    accepted-argument set."""
    repo = _make_fake_reify_repo(tmp_path)
    before_config = _read_config(repo)
    before_commits = _commit_count(repo)

    result = _run_script(repo, "--bogus")

    assert result.returncode != 0, (
        f"Expected non-zero exit on an unrecognized argument; got 0\n"
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    assert result.stderr.strip(), f"Expected an error message on stderr; got stderr={result.stderr!r}"
    assert _read_config(repo) == before_config, "unknown arg must not mutate orchestrator.yaml"
    assert _commit_count(repo) == before_commits, "unknown arg must not create a commit"


# ---------------------------------------------------------------------------
# step-13: RED -- the script file itself must be executable
# ---------------------------------------------------------------------------

def test_script_is_executable():
    """The working-tree script must carry the executable bit (mode 100755)
    -- pins the os.X_OK requirement enforced by ε2's fused-memory
    deterministic_task_guard at submit_task time for before_done.script."""
    assert os.access(SCRIPT, os.X_OK), (
        f"Expected {SCRIPT} to be executable (os.X_OK); it is not. "
        f"Run: chmod +x {SCRIPT}"
    )


# ---------------------------------------------------------------------------
# amend: robustness -- a missing verify_env: anchor (or any other insert
# failure) must fail loudly, not silently report success without flipping
# anything (reviewer findings #1 and #4).
# ---------------------------------------------------------------------------

def test_apply_fails_loudly_when_verify_env_anchor_missing(tmp_path):
    """If the config has no top-level verify_env: anchor, apply must fail
    loudly (non-zero exit, stderr error, no mutation, no commit, no reload
    signal) instead of silently reporting success without flipping the
    knob -- otherwise a deterministic deploy task driven by this script
    would be marked 'deployed-and-verified' despite the knob never having
    been set."""
    repo = _make_fake_reify_repo(tmp_path, state="no_verify_env")
    before_config = _read_config(repo)
    before_commits = _commit_count(repo)

    result = _run_script(repo)

    assert result.returncode != 0, (
        f"Expected non-zero exit when verify_env: anchor is missing; got 0\n"
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    assert result.stderr.strip(), (
        f"Expected an error message on stderr; got stderr={result.stderr!r}"
    )
    assert _read_config(repo) == before_config, (
        "must not mutate orchestrator.yaml when the anchor is missing"
    )
    assert _commit_count(repo) == before_commits, (
        "must not create a commit when the anchor is missing"
    )
    assert RELOAD_MARKER not in result.stdout, (
        "must not emit the reload marker when the flip could not be applied"
    )


# ---------------------------------------------------------------------------
# amend: robustness -- the mktemp+mv rewrite must preserve the config
# file's mode instead of silently resetting it to mktemp's default 0600
# (reviewer finding #2).
# ---------------------------------------------------------------------------

def test_apply_preserves_config_file_permissions(tmp_path):
    """apply must not silently reset orchestrator.yaml's file mode to
    mktemp's default 0600 via the mktemp+mv rewrite in apply_flip."""
    repo = _make_fake_reify_repo(tmp_path)
    config_path = repo / CONFIG_FILE
    config_path.chmod(0o644)

    result = _run_script(repo)

    assert result.returncode == 0, (
        f"Expected exit 0; got {result.returncode}\n"
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    mode = stat.S_IMODE(config_path.stat().st_mode)
    assert mode == 0o644, (
        f"Expected orchestrator.yaml to keep mode 0644 after the flip; "
        f"got {oct(mode)}"
    )


# ---------------------------------------------------------------------------
# amend: design_coherence -- pin --check's behavior on an already-flipped
# config as an intentional, tested contract rather than an untested
# accident of is_flipped-first precedence (reviewer finding #3).
# ---------------------------------------------------------------------------

def test_check_mode_on_already_flipped_reports_noop(tmp_path):
    """--check on an ALREADY-flipped config reports the same no-op state
    as apply (nothing would change) rather than printing the
    intended-diff line as if a flip were still pending -- applying would
    be a no-op, so that is what --check reports too."""
    repo = _make_fake_reify_repo(tmp_path, state="flipped")
    before_config = _read_config(repo)
    before_commits = _commit_count(repo)

    result = _run_script(repo, "--check")

    assert result.returncode == 0, (
        f"Expected exit 0; got {result.returncode}\n"
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    assert "already flipped" in result.stdout, (
        f"Expected --check on an already-flipped config to report the "
        f"no-op state; got: {result.stdout!r}"
    )
    assert RELOAD_MARKER not in result.stdout
    assert _read_config(repo) == before_config, (
        "--check must never mutate orchestrator.yaml"
    )
    assert _commit_count(repo) == before_commits, (
        "--check must never create a commit"
    )
