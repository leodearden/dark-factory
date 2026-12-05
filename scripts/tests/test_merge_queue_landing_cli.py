"""Tests for scripts/merge_queue_landing_cli.py, the landing command another
project's script calls, driven at its public interface: main(argv) in-process
over a real loopback socket against the stateful escalation MCP fake, with a
FakeMergeQueue behind it that lands for real in a temp git repo, plus one run
of the script by path."""
from __future__ import annotations

import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile

import merge_queue_landing_cli
import pytest
from config_reload_script_fakes import FakeEscalationMcp, commit_config, git, init_repo
from merge_queue_fakes import (
    TRANSPORT_FAULT,
    FakeMergeQueue,
    assert_no_landing_left_behind,
    deploy_tmpdir_env,
    main_tip,
)
from shared.whole_tree_guard_family import WHOLE_TREE_SCAN_TEST_TIMEOUT

pytestmark = [pytest.mark.timeout(WHOLE_TREE_SCAN_TEST_TIMEOUT), pytest.mark.medium]

SCRIPT = pathlib.Path(merge_queue_landing_cli.__file__).resolve()

LABEL = "docs-demo"
MESSAGE = "docs(test): decompose the demo PRD"
PRD = "plans/demo-prd.md"
PRD_SEED = b"# Demo PRD\n\nDraft.\n"
NEW = "plans/new.yaml"
DOCS = {
    PRD: b"# Demo PRD\n\nDecomposed.\n",
    NEW: b"capabilities: []\n",
}
DEPLOY_BRANCH = re.compile(rf"task/deploy-{LABEL}-\d{{8}}T\d{{6}}Z")
REFUSAL_KEYS = {"outcome", "failure", "state", "reason", "detail"}
STATUS_KEYS = {"branch", "tip_sha", "outcome", "state", "request_id", "landed_as", "reason"}


@pytest.fixture
def repo(tmp_path):
    """A target checkout with main checked out, tracking PRD as PRD_SEED; NEW
    is new to it."""
    checkout = init_repo(tmp_path)
    commit_config(checkout, "project_root: /nowhere\n")
    (checkout / PRD).parent.mkdir()
    (checkout / PRD).write_bytes(PRD_SEED)
    git(checkout, "add", PRD)
    git(checkout, "commit", "-q", "-m", "seed the PRD")
    return checkout


def _content_files(tmp_path, files):
    """`--file PATH CONTENT_FILE` arguments for *files*, each content written
    under *tmp_path*, outside the target checkout."""
    authored = tmp_path / "authored"
    authored.mkdir(exist_ok=True)
    argv = []
    for index, (path, content) in enumerate(files.items()):
        content_file = authored / f"content-{index}"
        content_file.write_bytes(content)
        argv += ["--file", path, str(content_file)]
    return argv


def _submit_argv(repo, port, file_args, *, label=LABEL):
    return ["submit", "--repo", str(repo), "--port", str(port), "--label", label,
            "--base", main_tip(repo), "--message", MESSAGE, *file_args]


def _answer(capsys):
    """The one JSON object the command printed on stdout."""
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1, f"expected exactly one stdout line, got {lines}"
    return json.loads(lines[0])


def _run(queue, argv_of_port, capsys):
    """main() of the argv *argv_of_port* builds from the fake server's port,
    with *queue* behind it. Returns (exit code, answer, the tool calls)."""
    with FakeEscalationMcp(tool_handlers=queue.handlers()) as server:
        code = merge_queue_landing_cli.main(argv_of_port(server.port))
        calls = server.tool_calls()
    return code, _answer(capsys), calls


def _submit(repo, queue, tmp_path, capsys, files=DOCS, *, label=LABEL):
    file_args = _content_files(tmp_path, files)
    return _run(queue, lambda port: _submit_argv(repo, port, file_args, label=label), capsys)


def _assert_scratch_empty(scratch):
    assert os.listdir(scratch) == [], f"the deploy scratch dir was left: {os.listdir(scratch)}"


def _branch_exists(repo, branch):
    return subprocess.run(
        ["git", "-C", str(repo), "show-ref", "--verify", "--quiet", f"refs/heads/{branch}"],
    ).returncode == 0


# ---------------------------------------------------------------------------
# submit: the request is left in flight
# ---------------------------------------------------------------------------

def test_submit_returns_at_once_with_the_request_in_flight(repo, private_tempdir, tmp_path, capsys):
    base = main_tip(repo)
    queue = FakeMergeQueue(repo, states=["verifying"])

    code, answer, _ = _submit(repo, queue, tmp_path, capsys)

    assert code == 0, answer
    assert DEPLOY_BRANCH.fullmatch(answer["branch"]), answer
    assert answer == {
        "outcome": "submitted",
        "request_id": queue.request_id,
        "branch": answer["branch"],
        "tip_sha": answer["tip_sha"],
        "state": "queued",
    }
    (submitted,) = queue.calls_to("merge_request")
    assert submitted["wait_secs"] == 0
    assert submitted["lane"] == "normal"
    assert submitted["verified_green"] is False
    assert queue.calls_to("merge_status") == []
    assert queue.calls_to("merge_cancel") == []
    assert not queue.has_landed()
    assert main_tip(repo) == base
    assert _branch_exists(repo, answer["branch"])
    worktree = pathlib.Path(submitted["worktree"])
    assert worktree.is_dir(), "the submitted worktree was removed while its request is in flight"
    assert git(worktree, "rev-parse", "HEAD").strip() == answer["tip_sha"]
    tip = answer["tip_sha"]
    assert sorted(git(repo, "show", "--name-only", "--format=", tip).split()) == sorted(DOCS)
    assert _blob(repo, base, NEW) is None, f"{NEW} must be new to the base"
    for path, content in DOCS.items():
        assert _blob(repo, tip, path) == content


def _blob(repo, rev, path):
    """*path*'s content at *rev*, or None when *rev* has no such file."""
    proc = subprocess.run(
        ["git", "-C", str(repo), "cat-file", "blob", f"{rev}:{path}"], capture_output=True,
    )
    return proc.stdout if proc.returncode == 0 else None


def test_a_submit_whose_reply_was_lost_is_reported_in_flight(repo, private_tempdir, tmp_path,
                                                             capsys):
    queue = FakeMergeQueue(repo, lose_submit_reply=True)

    code, answer, _ = _submit(repo, queue, tmp_path, capsys)

    assert code == 0, answer
    assert answer["outcome"] == "submitted"
    assert answer["request_id"] is None
    assert answer["state"] == "unknown"
    assert _branch_exists(repo, answer["branch"])
    (submitted,) = queue.calls_to("merge_request")
    assert pathlib.Path(submitted["worktree"]).is_dir()


def test_a_submit_the_queue_settles_as_landed_answers_landed(repo, private_tempdir, tmp_path,
                                                             capsys):
    queue = FakeMergeQueue(repo, submit="already_merged")

    code, answer, _ = _submit(repo, queue, tmp_path, capsys)

    assert code == 0, answer
    assert answer == {
        "outcome": "landed",
        "request_id": queue.request_id,
        "branch": answer["branch"],
        "tip_sha": answer["tip_sha"],
        "landed_as": queue.merge_sha,
    }
    assert queue.merge_sha == main_tip(repo)
    assert queue.calls_to("merge_status") == []
    _assert_torn_down(repo, private_tempdir)


def test_an_attached_submit_polled_by_branch_reports_no_request_id(repo, private_tempdir, tmp_path,
                                                                    capsys):
    """Polled by branch, the attached reply's request_id is the submitting
    call's own, which the queue never enqueued: not the request's id."""
    queue = FakeMergeQueue(repo, submit={"status": "attached", "poll_by": "branch",
                                         "inflight_request_id": None})

    code, answer, _ = _submit(repo, queue, tmp_path, capsys)

    assert code == 0, answer
    assert answer["outcome"] == "submitted"
    assert answer["state"] == "attached"
    assert answer["request_id"] is None, answer
    assert _branch_exists(repo, answer["branch"])


# ---------------------------------------------------------------------------
# submit: refusals
# ---------------------------------------------------------------------------

def _assert_refused(code, answer, failure, repo, scratch):
    assert code == 1, answer
    assert set(answer) == REFUSAL_KEYS, answer
    assert answer["outcome"] == "refused"
    assert answer["failure"] == failure, answer
    assert answer["detail"], answer
    assert_no_landing_left_behind(repo)
    _assert_scratch_empty(scratch)


def test_content_equal_to_the_base_is_refused_before_any_call(repo, private_tempdir, tmp_path,
                                                              capsys):
    queue = FakeMergeQueue(repo)

    code, answer, calls = _submit(repo, queue, tmp_path, capsys, {PRD: PRD_SEED})

    _assert_refused(code, answer, "invalid_change", repo, private_tempdir)
    assert calls == []


def test_a_content_file_that_does_not_exist_is_refused_before_any_call(repo, private_tempdir,
                                                                       tmp_path,
                                                                       capsys):
    queue = FakeMergeQueue(repo)
    missing = tmp_path / "authored" / "never-written"
    file_args = ["--file", PRD, str(missing)]

    code, answer, calls = _run(queue, lambda port: _submit_argv(repo, port, file_args), capsys)

    _assert_refused(code, answer, "invalid_change", repo, private_tempdir)
    assert str(missing) in answer["detail"], answer
    assert calls == []


def test_uncommitted_state_at_a_landed_path_is_refused_before_any_call(repo, private_tempdir,
                                                                       tmp_path,
                                                                       capsys):
    (repo / PRD).write_bytes(b"# Demo PRD\n\nAn uncommitted edit.\n")
    queue = FakeMergeQueue(repo)

    code, answer, calls = _submit(repo, queue, tmp_path, capsys)

    assert code == 1, answer
    assert answer["failure"] == "checkout_dirty", answer
    assert calls == []
    assert_no_landing_left_behind(repo)
    _assert_scratch_empty(private_tempdir)


def test_a_path_given_twice_is_refused_before_any_call(repo, private_tempdir, tmp_path, capsys):
    queue = FakeMergeQueue(repo)
    file_args = _content_files(tmp_path, {PRD: DOCS[PRD]}) * 2

    code, answer, calls = _run(queue, lambda port: _submit_argv(repo, port, file_args), capsys)

    _assert_refused(code, answer, "invalid_change", repo, private_tempdir)
    assert "given twice" in answer["detail"], answer
    assert calls == []


def test_a_scratch_directory_the_host_refuses_is_refused_before_any_call(repo, tmp_path,
                                                                       monkeypatch, capsys):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "no-such-tmpdir"))
    queue = FakeMergeQueue(repo)

    code, answer, calls = _submit(repo, queue, tmp_path, capsys)

    assert code == 1, answer
    assert set(answer) == REFUSAL_KEYS, answer
    assert answer["failure"] == "scratch_write_failed", answer
    assert calls == []
    assert_no_landing_left_behind(repo)


def test_a_crash_is_answered_apart_from_a_refusal(repo, private_tempdir, tmp_path, capsys):
    """A submit reply this client cannot read, polled by a task it does not
    name, crashes the command: an answer with its own outcome and exit code,
    which a caller branching on a refusal's cannot mistake for one."""
    queue = FakeMergeQueue(repo, submit={"status": "queued", "poll_by": "task_id"})

    code, answer, _ = _submit(repo, queue, tmp_path, capsys)

    assert code == 3, answer
    assert set(answer) == {"outcome", "error"}, answer
    assert answer["outcome"] == "crashed"
    assert answer["error"].startswith("KeyError"), answer
    assert_no_landing_left_behind(repo)
    _assert_scratch_empty(private_tempdir)


def test_a_submit_the_server_refuses_names_its_reason(repo, private_tempdir, tmp_path, capsys):
    refusal = "worktree is not a git checkout"
    queue = FakeMergeQueue(repo, submit={"error": refusal})

    code, answer, _ = _submit(repo, queue, tmp_path, capsys)

    _assert_refused(code, answer, "submit_rejected", repo, private_tempdir)
    assert answer["reason"] == refusal, answer


# ---------------------------------------------------------------------------
# status: how each deploy of the label settled
# ---------------------------------------------------------------------------

def _submitted(repo, queue, tmp_path, capsys):
    """The answer of a submit that left its request in flight through *queue*."""
    code, answer, _ = _submit(repo, queue, tmp_path, capsys)
    assert code == 0 and answer["outcome"] == "submitted", answer
    return answer


def _status(repo, queue, capsys, *, label=LABEL):
    """`status` of *label* through a fresh server over *queue*. Returns (the
    deploys it reported, the tool calls it made)."""
    def argv_of_port(port):
        return ["status", "--repo", str(repo), "--port", str(port), "--label", label]

    code, answer, calls = _run(queue, argv_of_port, capsys)
    assert code == 0, answer
    assert set(answer) == {"deploys"}, answer
    for deploy in answer["deploys"]:
        assert set(deploy) == STATUS_KEYS, deploy
    return answer["deploys"], calls


def _assert_torn_down(repo, scratch):
    assert_no_landing_left_behind(repo)
    _assert_scratch_empty(scratch)


def _assert_kept(repo, queue, submitted):
    assert _branch_exists(repo, submitted["branch"])
    (request,) = queue.calls_to("merge_request")
    assert pathlib.Path(request["worktree"]).is_dir(), "a deploy that may still land lost its worktree"


def test_a_deploy_the_status_poll_finds_landed_reports_its_merge(repo, private_tempdir, tmp_path,
                                                                 capsys):
    queue = FakeMergeQueue(repo, states=["done"], landing="merge")
    submitted = _submitted(repo, queue, tmp_path, capsys)

    (deploy,), _ = _status(repo, queue, capsys)

    assert deploy["branch"] == submitted["branch"]
    assert deploy["tip_sha"] == submitted["tip_sha"]
    assert deploy["outcome"] == "landed", deploy
    assert deploy["request_id"] == queue.request_id
    assert deploy["landed_as"] == queue.merge_sha == main_tip(repo)
    _assert_torn_down(repo, private_tempdir)


def test_a_rebased_landing_reports_the_patch_equal_commit_on_main(repo, private_tempdir, tmp_path,
                                                                    capsys):
    queue = FakeMergeQueue(repo, states=["done"], landing="cherry_pick")
    submitted = _submitted(repo, queue, tmp_path, capsys)

    (deploy,), _ = _status(repo, queue, capsys)

    assert deploy["outcome"] == "landed", deploy
    assert deploy["landed_as"] == main_tip(repo)
    assert deploy["landed_as"] != submitted["tip_sha"]
    _assert_torn_down(repo, private_tempdir)


def test_a_deploy_main_already_carries_is_landed_without_asking_the_queue(repo, private_tempdir,
                                                                          tmp_path, capsys):
    queue = FakeMergeQueue(repo, states=["verifying"])
    submitted = _submitted(repo, queue, tmp_path, capsys)
    git(repo, "merge", "--no-ff", "-q", "-m", "land the deploy", submitted["branch"])
    merge = main_tip(repo)
    (repo / "unrelated.txt").write_text("a later change\n")
    git(repo, "add", "unrelated.txt")
    git(repo, "commit", "-q", "-m", "a later change on main")

    (deploy,), calls = _status(repo, queue, capsys)

    assert deploy["outcome"] == "landed", deploy
    assert deploy["landed_as"] == merge != main_tip(repo)
    assert calls == []
    _assert_torn_down(repo, private_tempdir)


def test_a_deploy_the_queue_still_verifies_is_in_flight_and_kept(repo, private_tempdir, tmp_path,
                                                                  capsys):
    queue = FakeMergeQueue(repo, states=["verifying"])
    submitted = _submitted(repo, queue, tmp_path, capsys)

    (deploy,), _ = _status(repo, queue, capsys)

    assert deploy["outcome"] == "in_flight", deploy
    assert deploy["state"] == "verifying"
    assert deploy["request_id"] == queue.request_id
    assert deploy["landed_as"] is None
    _assert_kept(repo, queue, submitted)


def test_a_deploy_whose_status_poll_is_dropped_is_in_flight_and_kept(repo, private_tempdir,
                                                                     tmp_path,
                                                                     capsys):
    """A dropped poll cannot rule out that the request lands."""
    queue = FakeMergeQueue(repo, states=[TRANSPORT_FAULT])
    submitted = _submitted(repo, queue, tmp_path, capsys)

    (deploy,), _ = _status(repo, queue, capsys)

    assert deploy["outcome"] == "in_flight", deploy
    assert deploy["state"] is None
    _assert_kept(repo, queue, submitted)


@pytest.mark.parametrize("settled", [
    {"state": "conflict", "reason": "rebase conflict in Dockerfile"},
    {"state": "abandoned", "reason": "cancelled by operator"},
], ids=lambda settled: settled["state"])
def test_a_deploy_that_settled_without_landing_names_the_queues_reason(repo, private_tempdir,
                                                                       tmp_path,
                                                                       capsys, settled):
    before = main_tip(repo)
    queue = FakeMergeQueue(repo, states=[settled])
    _submitted(repo, queue, tmp_path, capsys)

    (deploy,), _ = _status(repo, queue, capsys)

    assert deploy["outcome"] == "not_landed", deploy
    assert deploy["state"] == settled["state"]
    assert deploy["reason"] == settled["reason"]
    assert deploy["landed_as"] is None
    assert main_tip(repo) == before
    _assert_torn_down(repo, private_tempdir)


def _hand_made_deploy(repo, tmp_path, stamp):
    """A deploy branch of LABEL stamped *stamp*, carrying a commit main does
    not, with no worktree left holding it."""
    branch = f"task/deploy-{LABEL}-{stamp}"
    worktree = tmp_path / f"hand-made-{stamp}"
    git(repo, "worktree", "add", "-q", "-b", branch, str(worktree), "main")
    (worktree / "later.txt").write_text("a later deploy\n")
    git(worktree, "add", "later.txt")
    git(worktree, "commit", "-q", "-m", "a later deploy")
    git(repo, "worktree", "remove", str(worktree))
    return branch


def _removing_main_after(handler, repo):
    """*handler*, deleting *repo*'s main once it has a reply and before that
    reply goes out."""
    def answer_then_remove_main(arguments):
        reply = handler(arguments)
        git(repo, "update-ref", "-d", "refs/heads/main")
        return reply
    return answer_then_remove_main


def test_a_status_that_fails_partway_loses_no_deploys_result(repo, private_tempdir, tmp_path,
                                                             capsys):
    """status tears a deploy down only once every deploy of the label is
    classified, so one that fails to classify costs no earlier result."""
    landed = _submitted(repo, FakeMergeQueue(repo, states=["verifying"]), tmp_path, capsys)
    git(repo, "merge", "--no-ff", "-q", "-m", "land the deploy", landed["branch"])
    merge = main_tip(repo)
    later = _hand_made_deploy(repo, tmp_path, "29991231T000000Z")
    queue = FakeMergeQueue(repo, states={
        later.removeprefix("task/"): [{"state": "abandoned", "reason": "cancelled by operator"}],
    })
    handlers = queue.handlers()
    handlers["merge_status"] = _removing_main_after(handlers["merge_status"], repo)

    with FakeEscalationMcp(tool_handlers=handlers) as server:
        code = merge_queue_landing_cli.main(
            ["status", "--repo", str(repo), "--port", str(server.port), "--label", LABEL])
    failed = _answer(capsys)
    git(repo, "update-ref", "refs/heads/main", merge)

    assert code == 1, failed
    assert failed["failure"] == "git_failed", failed
    deploys, _ = _status(repo, queue, capsys)
    assert [(deploy["branch"], deploy["outcome"]) for deploy in deploys] == [
        (landed["branch"], "landed"), (later, "not_landed"),
    ], deploys
    assert deploys[0]["landed_as"] == merge
    _assert_torn_down(repo, private_tempdir)


def test_a_status_git_cannot_answer_is_refused_and_tears_nothing_down(repo, private_tempdir,
                                                                      tmp_path,
                                                                      capsys):
    queue = FakeMergeQueue(repo, states=["verifying"])
    submitted = _submitted(repo, queue, tmp_path, capsys)

    code, answer, calls = _run(queue, lambda port: [
        "status", "--repo", str(repo), "--port", str(port), "--label", LABEL,
        "--main-branch", "no-such-branch",
    ], capsys)

    assert code == 1, answer
    assert set(answer) == REFUSAL_KEYS, answer
    assert answer["outcome"] == "refused"
    assert answer["failure"] == "git_failed", answer
    assert "no-such-branch" in answer["detail"], answer
    assert calls == []
    _assert_kept(repo, queue, submitted)


def test_a_checkout_without_a_deploy_of_the_label_reports_none_and_asks_nothing(repo,
                                                                                private_tempdir,
                                                                                tmp_path, capsys):
    other = f"task/deploy-{LABEL}-x-20261114T050000Z"
    worktree = tmp_path / "other-label-worktree"
    git(repo, "branch", "--no-track", other, "main")
    git(repo, "worktree", "add", "-q", str(worktree), other)

    deploys, calls = _status(repo, FakeMergeQueue(repo, states={}), capsys)

    assert deploys == []
    assert calls == []
    assert worktree.is_dir()
    assert _branch_exists(repo, other)


# ---------------------------------------------------------------------------
# submit: a second submit of a label is reported, not stacked
# ---------------------------------------------------------------------------

SECOND = {PRD: b"# Demo PRD\n\nDecomposed again.\n"}


def _deploy_branches(repo):
    refs = git(repo, "for-each-ref", "--format=%(refname:short)", "refs/heads/task/")
    return [branch for branch in refs.split() if DEPLOY_BRANCH.fullmatch(branch)]


def test_a_second_submit_while_the_first_may_still_land_is_refused(repo, private_tempdir, tmp_path,
                                                                    capsys):
    queue = FakeMergeQueue(repo, states=["verifying"])
    first = _submitted(repo, queue, tmp_path, capsys)

    code, answer, _ = _submit(repo, queue, tmp_path, capsys, SECOND)

    assert code == 1, answer
    assert set(answer) == REFUSAL_KEYS | {"in_flight"}, answer
    assert answer["outcome"] == "refused"
    assert answer["failure"] == "deploy_in_flight", answer
    assert first["branch"] in answer["detail"], answer
    assert answer["in_flight"] == [{
        "branch": first["branch"],
        "tip_sha": first["tip_sha"],
        "outcome": "in_flight",
        "state": "verifying",
        "request_id": queue.request_id,
        "landed_as": None,
        "reason": None,
    }]
    assert len(queue.calls_to("merge_request")) == 1
    assert _deploy_branches(repo) == [first["branch"]]
    _assert_kept(repo, queue, first)


def test_a_second_submit_while_the_first_ones_poll_is_dropped_is_refused(repo, private_tempdir,
                                                                         tmp_path, capsys):
    """A dropped poll cannot rule out that the first request lands."""
    queue = FakeMergeQueue(repo, states=[TRANSPORT_FAULT])
    first = _submitted(repo, queue, tmp_path, capsys)

    code, answer, _ = _submit(repo, queue, tmp_path, capsys, SECOND)

    assert code == 1, answer
    assert answer["failure"] == "deploy_in_flight", answer
    assert "its poll was dropped" in answer["detail"], answer
    (deploy,) = answer["in_flight"]
    assert deploy["branch"] == first["branch"]
    assert deploy["outcome"] == "in_flight"
    assert deploy["state"] is None
    assert deploy["request_id"] is None
    assert len(queue.calls_to("merge_request")) == 1
    _assert_kept(repo, queue, first)


def test_a_second_submit_after_the_first_settled_tears_it_down_and_submits(repo, private_tempdir,
                                                                           tmp_path, capsys):
    queue = FakeMergeQueue(repo, states=[{"state": "abandoned", "reason": "cancelled by operator"}])
    _submitted(repo, queue, tmp_path, capsys)
    (first_request,) = queue.calls_to("merge_request")

    code, answer, _ = _submit(repo, queue, tmp_path, capsys, SECOND)

    assert code == 0, answer
    assert answer["outcome"] == "submitted"
    assert not pathlib.Path(first_request["worktree"]).exists(), "the settled deploy was kept"
    assert _deploy_branches(repo) == [answer["branch"]]
    assert git(repo, "rev-parse", answer["branch"]).strip() == answer["tip_sha"]
    second_request = queue.calls_to("merge_request")[-1]
    assert pathlib.Path(second_request["worktree"]).is_dir()


# ---------------------------------------------------------------------------
# The cross-project invocation form: the script run by path
# ---------------------------------------------------------------------------

def test_the_script_run_by_path_submits_and_answers_one_json_line(repo, tmp_path):
    env = deploy_tmpdir_env(tmp_path)
    queue = FakeMergeQueue(repo, states=["verifying"])
    file_args = _content_files(tmp_path, DOCS)

    with FakeEscalationMcp(tool_handlers=queue.handlers()) as server:
        proc = subprocess.run(
            [sys.executable, str(SCRIPT), *_submit_argv(repo, server.port, file_args)],
            capture_output=True, text=True, env=env,
        )

    assert proc.returncode == 0, proc.stderr
    lines = proc.stdout.splitlines()
    assert len(lines) == 1, proc.stdout
    assert json.loads(lines[0])["outcome"] == "submitted"
