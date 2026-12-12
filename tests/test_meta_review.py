"""P-H2.7b: тесты независимого LLM-ревьюера meta-edit PR (fah-verify).

Главные инварианты:
- approve возможен ТОЛЬКО при реальном вердикте LLM по NVIDIA-маршруту;
- без `REVIEW_API_KEY` ревьюер fail-closed: conclusion failure + комментарий
  «reviewer unavailable»;
- check run `meta-review` публикуется на head SHA именно того PR, который
  ревьюился (merger проверяет check run на head SHA).
"""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import meta_review  # noqa: E402

HEAD_SHA = "a" * 40
BASE_SHA = "b" * 40
REPO = "free-autonomy-harness/harness-work"

SNAPSHOT = {
    "version": "test",
    "lessons": [
        {
            "id": "lesson-1",
            "symptom": "агент забыл проверять base path",
            "cause": "base path не был в prompt",
            "action": "добавить в prompt проверку base path",
            "source_run": "run-1",
        }
    ],
}

PR_BODY = "\n".join(
    [
        "## Мета-редактор харнеса (P-H2.2)",
        "",
        "- Lesson id: `lesson-1`",
        "- source_run: `run-1`",
        "- Component: `prompt` (`work/scripts/prompt.md`)",
    ]
)


def make_pr(**overrides: object) -> dict:
    pr = {
        "number": 7,
        "state": "open",
        "merged": False,
        "title": "harness: meta-edit prompt from lesson lesson-1",
        "body": PR_BODY,
        "labels": [{"name": "harness:meta-edit"}],
        "head": {"sha": HEAD_SHA, "ref": "harness/meta-edit/20260101-lesson-1-prompt"},
        "base": {"sha": BASE_SHA, "ref": "main"},
    }
    pr.update(overrides)
    return pr


class FakeGH:
    """Подмена GitHub-клиента ревьюера."""

    def __init__(
        self,
        *,
        pr: dict | None = None,
        files: list[str] | None = None,
        diff: str = "--- a/scripts/prompt.md\n+++ b/scripts/prompt.md\n@@\n+rule\n",
        snapshot: dict | None = None,
        comment_error: Exception | None = None,
        issues: dict[int, dict] | None = None,
    ) -> None:
        self.pr = pr if pr is not None else make_pr()
        self.files = files if files is not None else ["scripts/prompt.md"]
        self.diff = diff
        self.snapshot = snapshot if snapshot is not None else SNAPSHOT
        self.comment_error = comment_error
        self.issues = (
            issues
            if issues is not None
            else {42: {"title": "Починить publish", "body": "Симптом: X. Нужно: Y."}}
        )
        self.check_runs: list[dict] = []
        self.comments: list[str] = []

    def get_pull(self, repo: str, number: int) -> dict:
        return self.pr

    def get_pull_files(self, repo: str, number: int) -> list[dict]:
        return [{"filename": name} for name in self.files]

    def get_pull_diff(self, repo: str, number: int) -> str:
        return self.diff

    def get_file_text(self, repo: str, path: str, ref: str) -> str:
        return json.dumps(self.snapshot)

    def get_issue(self, repo: str, number: int) -> dict:
        issue = self.issues.get(number) if isinstance(self.issues, dict) else None
        if issue is None:
            raise meta_review.ReviewError(f"issue {number} not found")
        return issue

    def create_check_run(
        self,
        repo: str,
        head_sha: str,
        *,
        conclusion: str,
        title: str,
        summary: str,
        details_url: str = "",
    ) -> dict:
        self.check_runs.append(
            {
                "repo": repo,
                "head_sha": head_sha,
                "conclusion": conclusion,
                "title": title,
                "summary": summary,
            }
        )
        return {}

    def comment(self, repo: str, number: int, body: str) -> None:
        if self.comment_error is not None:
            raise self.comment_error
        self.comments.append(body)


class NvidiaCallTest(unittest.TestCase):
    """Регрессия 2026-12-08: у reasoning-моделей пустой content при малом
    max_tokens; бюджет увеличен, диагностика различает «нет ответа» и
    «модель не дошла до ответа»."""

    def _response(self, payload: dict) -> object:
        body = json.dumps(payload).encode("utf-8")
        response = mock.MagicMock()
        response.read.return_value = body
        response.__enter__.return_value = response
        return response

    def test_max_tokens_budget_and_content(self) -> None:
        captured = {}

        def fake_urlopen(req: object, timeout: int = 0) -> object:
            captured["payload"] = json.loads(req.data)
            return self._response({
                "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]
            })

        with mock.patch("urllib.request.urlopen", fake_urlopen):
            result = meta_review.call_nvidia("key", prompt="p", model="m")
        self.assertEqual(result, "ok")
        self.assertEqual(captured["payload"]["max_tokens"], 16384)

    def test_empty_content_with_reasoning_is_diagnosed(self) -> None:
        def fake_urlopen(req: object, timeout: int = 0) -> object:
            return self._response({
                "choices": [{
                    "message": {"content": "", "reasoning_content": "длинные размышления"},
                    "finish_reason": "length",
                }]
            })

        with mock.patch("urllib.request.urlopen", fake_urlopen):
            with self.assertRaises(meta_review.ReviewError) as ctx:
                meta_review.call_nvidia("key", prompt="p", model="m")
        self.assertIn("reasoning", str(ctx.exception))
        self.assertIn("max_tokens", str(ctx.exception))


class VerdictParseTest(unittest.TestCase):
    def test_parses_plain_json(self) -> None:
        verdict, reasons = meta_review.parse_verdict(
            '{"verdict": "approve", "reasons": ["ок"]}'
        )
        self.assertEqual(verdict, "approve")
        self.assertEqual(reasons, ["ок"])

    def test_parses_fenced_json(self) -> None:
        verdict, reasons = meta_review.parse_verdict(
            '```json\n{"verdict": "reject", "reasons": ["нет"]}\n```'
        )
        self.assertEqual(verdict, "reject")
        self.assertEqual(reasons, ["нет"])

    def test_rejects_unknown_verdict(self) -> None:
        with self.assertRaises(meta_review.ReviewError):
            meta_review.parse_verdict('{"verdict": "maybe", "reasons": ["x"]}')

    def test_rejects_garbage(self) -> None:
        with self.assertRaises(meta_review.ReviewError):
            meta_review.parse_verdict("всё хорошо, approve")

    def test_rejects_missing_reasons(self) -> None:
        with self.assertRaises(meta_review.ReviewError):
            meta_review.parse_verdict('{"verdict": "approve", "reasons": []}')


class GuardTest(unittest.TestCase):
    def test_allow_list_accepts_single_component(self) -> None:
        self.assertEqual(
            meta_review.check_allow_list(["scripts/prompt.md"]), "scripts/prompt.md"
        )

    # B-02: только literal exact paths, нормализация запрещена.
    def test_allow_list_rejects_work_prefixed_path(self) -> None:
        with self.assertRaises(meta_review.ReviewError):
            meta_review.check_allow_list(["work/memory/playbook.md"])

    def test_allow_list_rejects_backslash_path(self) -> None:
        with self.assertRaises(meta_review.ReviewError):
            meta_review.check_allow_list(["scripts\\prompt.md"])

    def test_allow_list_rejects_whitespace_padded_path(self) -> None:
        with self.assertRaises(meta_review.ReviewError):
            meta_review.check_allow_list(["scripts/prompt.md "])

    def test_allow_list_rejects_dot_slash_prefix(self) -> None:
        with self.assertRaises(meta_review.ReviewError):
            meta_review.check_allow_list(["./scripts/prompt.md"])

    def test_allow_list_rejects_double_slash_path(self) -> None:
        with self.assertRaises(meta_review.ReviewError):
            meta_review.check_allow_list(["scripts//prompt.md"])

    def test_allow_list_rejects_two_files_aliasing_to_one_name(self) -> None:
        # Два РЕАЛЬНЫХ файла, которые старая нормализация сводила к одному
        # allow-list пути, — reject (path-alias bypass закрыт).
        with self.assertRaises(meta_review.ReviewError):
            meta_review.check_allow_list(
                ["scripts/prompt.md", "work/scripts/prompt.md"]
            )

    def test_allow_list_rejects_multi_file(self) -> None:
        with self.assertRaises(meta_review.ReviewError):
            meta_review.check_allow_list(["scripts/prompt.md", "memory/playbook.md"])

    def test_allow_list_rejects_foreign_file(self) -> None:
        with self.assertRaises(meta_review.ReviewError):
            meta_review.check_allow_list(["scripts/model_chain.json"])

    def test_lesson_id_from_pr_body(self) -> None:
        self.assertEqual(meta_review.parse_lesson_id(PR_BODY), "lesson-1")

    def test_lesson_id_absent(self) -> None:
        self.assertIsNone(meta_review.parse_lesson_id("ничего полезного"))


class ReviewFlowTest(unittest.TestCase):
    def _llm(self, verdict: str, reason: str = "ок"):
        calls: list[dict] = []

        def fake_llm(api_key: str, *, prompt: str, model: str = "", **kwargs) -> str:
            calls.append({"api_key": api_key, "prompt": prompt, "model": model})
            return json.dumps({"verdict": verdict, "reasons": [reason]})

        return fake_llm, calls

    def test_approve_creates_success_check_run(self) -> None:
        gh = FakeGH()
        llm, calls = self._llm("approve")
        result = meta_review.review_pull(
            gh,
            repo=REPO,
            pr_number=7,
            head_sha_hint=HEAD_SHA,
            review_api_key="secret",
            model="moonshotai/kimi-k3.1-pro",
            llm=llm,
        )
        self.assertEqual(result["verdict"], "approve")
        self.assertEqual(result["conclusion"], "success")
        self.assertTrue(result["check_posted"])
        self.assertEqual(len(gh.check_runs), 1)
        self.assertEqual(gh.check_runs[0]["conclusion"], "success")
        self.assertIn("approve", gh.check_runs[0]["title"])
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["api_key"], "secret")
        self.assertIn("lesson-1", calls[0]["prompt"])
        self.assertIn("+rule", calls[0]["prompt"])
        self.assertTrue(gh.comments)
        self.assertIn("approve", gh.comments[0])

    def test_reject_creates_failure_check_run(self) -> None:
        gh = FakeGH()
        llm, _ = self._llm("reject", "правило противоречит уроку")
        result = meta_review.review_pull(
            gh,
            repo=REPO,
            pr_number=7,
            review_api_key="secret",
            llm=llm,
        )
        self.assertEqual(result["verdict"], "reject")
        self.assertEqual(result["conclusion"], "failure")
        self.assertEqual(len(gh.check_runs), 1)
        self.assertEqual(gh.check_runs[0]["conclusion"], "failure")
        self.assertIn("противоречит уроку", gh.comments[0])

    def test_check_run_uses_pr_head_sha(self) -> None:
        gh = FakeGH()
        llm, _ = self._llm("approve")
        meta_review.review_pull(
            gh,
            repo=REPO,
            pr_number=7,
            head_sha_hint=HEAD_SHA,
            review_api_key="secret",
            llm=llm,
        )
        self.assertEqual(gh.check_runs[0]["head_sha"], HEAD_SHA)
        self.assertNotEqual(gh.check_runs[0]["head_sha"], BASE_SHA)

    def test_head_sha_mismatch_is_rejected(self) -> None:
        gh = FakeGH()
        llm, calls = self._llm("approve")
        result = meta_review.review_pull(
            gh,
            repo=REPO,
            pr_number=7,
            head_sha_hint="c" * 40,
            review_api_key="secret",
            llm=llm,
        )
        self.assertEqual(calls, [])
        self.assertEqual(result["conclusion"], "failure")
        self.assertEqual(result["verdict"], "reject")
        # Check run ставится на актуальный head PR, а не на устаревший event.
        self.assertEqual(len(gh.check_runs), 1)
        self.assertEqual(gh.check_runs[0]["head_sha"], HEAD_SHA)

    def test_fail_closed_without_api_key(self) -> None:
        gh = FakeGH()
        llm, calls = self._llm("approve")
        result = meta_review.review_pull(
            gh,
            repo=REPO,
            pr_number=7,
            review_api_key="",
            llm=llm,
        )
        self.assertEqual(calls, [])
        self.assertEqual(result["verdict"], "unavailable")
        self.assertEqual(result["conclusion"], "failure")
        self.assertEqual(len(gh.check_runs), 1)
        self.assertEqual(gh.check_runs[0]["conclusion"], "failure")
        self.assertIn("reviewer unavailable", gh.check_runs[0]["title"])
        self.assertIn("reviewer unavailable", gh.comments[0])

    def test_unparsable_answer_is_failure(self) -> None:
        gh = FakeGH()

        def broken_llm(api_key: str, *, prompt: str, model: str = "", **kwargs) -> str:
            return "точно approve, доверься мне"

        result = meta_review.review_pull(
            gh,
            repo=REPO,
            pr_number=7,
            review_api_key="secret",
            llm=broken_llm,
        )
        self.assertEqual(result["conclusion"], "failure")
        self.assertEqual(result["verdict"], "unavailable")
        self.assertEqual(gh.check_runs[0]["conclusion"], "failure")

    def test_missing_label_is_failure(self) -> None:
        gh = FakeGH(pr=make_pr(labels=[]))
        llm, calls = self._llm("approve")
        result = meta_review.review_pull(
            gh,
            repo=REPO,
            pr_number=7,
            review_api_key="secret",
            llm=llm,
        )
        self.assertEqual(calls, [])
        self.assertEqual(result["conclusion"], "failure")
        self.assertEqual(result["verdict"], "reject")
        self.assertEqual(gh.check_runs[0]["conclusion"], "failure")
        self.assertIn("harness:meta-edit", gh.comments[0])

    def test_non_allowlist_file_is_failure(self) -> None:
        gh = FakeGH(files=["scripts/model_chain.json"])
        llm, calls = self._llm("approve")
        result = meta_review.review_pull(
            gh,
            repo=REPO,
            pr_number=7,
            review_api_key="secret",
            llm=llm,
        )
        self.assertEqual(calls, [])
        self.assertEqual(result["conclusion"], "failure")
        self.assertEqual(gh.check_runs[0]["conclusion"], "failure")

    def test_unknown_lesson_is_failure(self) -> None:
        gh = FakeGH(snapshot={"lessons": [{"id": "other"}]})
        llm, calls = self._llm("approve")
        result = meta_review.review_pull(
            gh,
            repo=REPO,
            pr_number=7,
            review_api_key="secret",
            llm=llm,
        )
        self.assertEqual(calls, [])
        self.assertEqual(result["conclusion"], "failure")
        self.assertEqual(gh.check_runs[0]["conclusion"], "failure")

    def test_closed_pr_is_failure(self) -> None:
        gh = FakeGH(pr=make_pr(state="closed"))
        llm, calls = self._llm("approve")
        result = meta_review.review_pull(
            gh,
            repo=REPO,
            pr_number=7,
            review_api_key="secret",
            llm=llm,
        )
        self.assertEqual(calls, [])
        self.assertEqual(result["conclusion"], "failure")


class MainTest(unittest.TestCase):
    def _run(self, gh: FakeGH, argv: list[str], env: dict[str, str]) -> tuple[int, dict]:
        with tempfile.TemporaryDirectory() as tmp:
            out = str(Path(tmp) / "result.json")
            argv = argv + ["--out", out]
            with mock.patch.dict(os.environ, env, clear=False), mock.patch.object(
                meta_review, "GitHub", lambda token: gh
            ), redirect_stdout(io.StringIO()):
                rc = meta_review.main(argv)
            data = json.loads(Path(out).read_text(encoding="utf-8"))
        return rc, data

    def test_main_without_key_fails_closed(self) -> None:
        gh = FakeGH()
        rc, data = self._run(
            gh,
            ["--repo", REPO, "--pr", "7", "--head-sha", HEAD_SHA],
            {"GH_TOKEN": "t", "REVIEW_API_KEY": ""},
        )
        self.assertEqual(rc, 0)
        self.assertEqual(data["conclusion"], "failure")
        self.assertEqual(data["verdict"], "unavailable")
        self.assertEqual(len(gh.check_runs), 1)
        self.assertEqual(gh.check_runs[0]["head_sha"], HEAD_SHA)
        self.assertIn("reviewer unavailable", gh.comments[0])

    def test_main_posts_failure_check_run_on_error(self) -> None:
        gh = FakeGH()
        gh.get_pull = lambda repo, number: (_ for _ in ()).throw(
            meta_review.GitHubError(404, "not found", "/pulls/7")
        )
        rc, data = self._run(
            gh,
            ["--repo", REPO, "--pr", "7", "--head-sha", HEAD_SHA],
            {"GH_TOKEN": "t", "REVIEW_API_KEY": "secret"},
        )
        self.assertEqual(rc, 2)
        self.assertEqual(data["conclusion"], "failure")
        self.assertEqual(len(gh.check_runs), 1)
        self.assertEqual(gh.check_runs[0]["head_sha"], HEAD_SHA)
        self.assertEqual(gh.check_runs[0]["conclusion"], "failure")

    def test_main_post_failure_mode(self) -> None:
        gh = FakeGH()
        rc, data = self._run(
            gh,
            [
                "--repo",
                REPO,
                "--pr",
                "7",
                "--head-sha",
                HEAD_SHA,
                "--post-failure",
                "--reason",
                "reviewer unavailable: workflow crashed",
            ],
            {"GH_TOKEN": "t"},
        )
        self.assertEqual(rc, 0)
        self.assertTrue(data["check_posted"])
        self.assertEqual(gh.check_runs[0]["conclusion"], "failure")
        self.assertIn("reviewer unavailable", gh.comments[0])


KERNEL_REPO = "free-autonomy-harness/harness-core"


def make_kernel_pr(**overrides: object) -> dict:
    pr = {
        "number": 41,
        "state": "open",
        "merged": False,
        "title": "fix(publish): kernel patch",
        "body": (
            "Closes https://github.com/free-autonomy-harness/harness-core/issues/42\n\n"
            "- Target: `core`\n"
        ),
        "labels": [],
        "head": {
            "sha": HEAD_SHA,
            "ref": "harness/issue-42-1717171717",
            "repo": {"full_name": KERNEL_REPO},
        },
        "base": {
            "sha": BASE_SHA,
            "ref": "main",
            "repo": {"full_name": KERNEL_REPO},
        },
    }
    pr.update(overrides)
    return pr


class KernelModeTest(unittest.TestCase):
    """Kernel PR (harness-core, ветка harness/issue-*): multi-file, без урока."""

    def _llm(self, verdict: str, reason: str = "ок"):
        calls: list[dict] = []

        def fake_llm(api_key: str, *, prompt: str, model: str = "", **kwargs) -> str:
            calls.append({"api_key": api_key, "prompt": prompt, "model": model})
            return json.dumps({"verdict": verdict, "reasons": [reason]})

        return fake_llm, calls

    def _kernel_gh(self, **kwargs) -> FakeGH:
        kwargs.setdefault("pr", make_kernel_pr())
        kwargs.setdefault(
            "files",
            ["publish/run.py", "tests/test_publish.py", "guard/check.py"],
        )
        return FakeGH(**kwargs)

    def test_kernel_pr_approve(self) -> None:
        gh = self._kernel_gh()
        llm, calls = self._llm("approve", "diff соответствует задаче, безопасно")
        result = meta_review.review_pull(
            gh, repo=KERNEL_REPO, pr_number=41, review_api_key="secret", llm=llm,
        )
        self.assertEqual(result["verdict"], "approve")
        self.assertEqual(result["conclusion"], "success")
        self.assertEqual(result["mode"], "kernel")
        self.assertEqual(result["issue"], 42)
        self.assertEqual(len(calls), 1)
        # В промпте — задача из issue, а не урок из published.json.
        self.assertIn("Симптом: X", calls[0]["prompt"])
        self.assertNotIn("published.json", calls[0]["prompt"])

    def test_kernel_pr_does_not_read_published_snapshot(self) -> None:
        class NoSnapshotGH(FakeGH):
            def get_file_text(self, repo, path, ref):  # noqa: ANN001
                raise AssertionError("kernel review must not read published.json")

        gh = NoSnapshotGH(
            pr=make_kernel_pr(),
            files=["publish/run.py"],
        )
        llm, _ = self._llm("approve")
        result = meta_review.review_pull(
            gh, repo=KERNEL_REPO, pr_number=41, review_api_key="secret", llm=llm,
        )
        self.assertEqual(result["conclusion"], "success")

    def test_kernel_multi_file_allowed(self) -> None:
        gh = self._kernel_gh(files=[f"publish/mod_{i}.py" for i in range(15)])
        llm, _ = self._llm("approve")
        result = meta_review.review_pull(
            gh, repo=KERNEL_REPO, pr_number=41, review_api_key="secret", llm=llm,
        )
        self.assertEqual(result["conclusion"], "success")

    def test_target_register_pr_approved_with_exact_manifest(self) -> None:
        pr = make_kernel_pr(
            title="targets: register fah-docs",
            head={
                "sha": HEAD_SHA,
                "ref": "harness/target-register/fah-docs",
                "repo": {"full_name": KERNEL_REPO},
            },
        )
        gh = self._kernel_gh(pr=pr, files=["targets/fah-docs.yml"])
        llm, calls = self._llm("approve", "манифест соответствует созданию репозитория")
        result = meta_review.review_pull(
            gh, repo=KERNEL_REPO, pr_number=41, review_api_key="secret", llm=llm,
        )
        self.assertEqual(result["conclusion"], "success")
        self.assertEqual(result["issue"], 42)
        self.assertEqual(len(calls), 1)

    def test_target_register_rejects_other_or_additional_files(self) -> None:
        for files in (["targets/other.yml"], ["targets/fah-docs.yml", "scripts/x.py"]):
            with self.subTest(files=files):
                pr = make_kernel_pr(
                    head={
                        "sha": HEAD_SHA,
                        "ref": "harness/target-register/fah-docs",
                        "repo": {"full_name": KERNEL_REPO},
                    }
                )
                gh = self._kernel_gh(pr=pr, files=files)
                llm, calls = self._llm("approve")
                result = meta_review.review_pull(
                    gh, repo=KERNEL_REPO, pr_number=41, review_api_key="secret", llm=llm,
                )
                self.assertEqual(result["conclusion"], "failure")
                self.assertEqual(calls, [])

    def test_kernel_immune_path_rejected_before_llm(self) -> None:
        gh = self._kernel_gh(files=["publish/run.py", "verify/scripts/meta_review.py"])
        llm, calls = self._llm("approve")
        result = meta_review.review_pull(
            gh, repo=KERNEL_REPO, pr_number=41, review_api_key="secret", llm=llm,
        )
        self.assertEqual(result["conclusion"], "failure")
        self.assertEqual(calls, [])  # LLM не вызывался — детерминированный отказ
        self.assertIn("immune", result["reasons"][0])

    def test_kernel_manage_settings_path_rejected(self) -> None:
        gh = self._kernel_gh(files=["manage-settings/scripts/kernel_merge.py"])
        llm, calls = self._llm("approve")
        result = meta_review.review_pull(
            gh, repo=KERNEL_REPO, pr_number=41, review_api_key="secret", llm=llm,
        )
        self.assertEqual(result["conclusion"], "failure")
        self.assertEqual(calls, [])

    def test_kernel_issue_fetch_failure_is_fail_closed(self) -> None:
        gh = self._kernel_gh(issues={})
        llm, calls = self._llm("approve")
        result = meta_review.review_pull(
            gh, repo=KERNEL_REPO, pr_number=41, review_api_key="secret", llm=llm,
        )
        self.assertEqual(result["conclusion"], "failure")
        self.assertEqual(calls, [])
        self.assertIn("issue", result["reasons"][0])

    def test_kernel_issue_pointing_to_pr_is_rejected(self) -> None:
        gh = self._kernel_gh(
            issues={42: {"title": "x", "body": "y", "pull_request": {"url": "..."}}}
        )
        llm, calls = self._llm("approve")
        result = meta_review.review_pull(
            gh, repo=KERNEL_REPO, pr_number=41, review_api_key="secret", llm=llm,
        )
        self.assertEqual(result["conclusion"], "failure")
        self.assertEqual(calls, [])

    def test_kernel_reject_path_sets_failure(self) -> None:
        gh = self._kernel_gh()
        llm, _ = self._llm("reject", "diff не решает задачу из issue")
        result = meta_review.review_pull(
            gh, repo=KERNEL_REPO, pr_number=41, review_api_key="secret", llm=llm,
        )
        self.assertEqual(result["conclusion"], "failure")
        self.assertEqual(gh.check_runs[0]["conclusion"], "failure")

    def test_kernel_pr_without_issue_link_and_branch_falls_back_to_branch(self) -> None:
        gh = self._kernel_gh(
            pr=make_kernel_pr(body="нет ссылки на issue"),
        )
        llm, _ = self._llm("approve")
        result = meta_review.review_pull(
            gh, repo=KERNEL_REPO, pr_number=41, review_api_key="secret", llm=llm,
        )
        self.assertEqual(result["issue"], 42)  # из ветки harness/issue-42-...

    def test_pr_without_label_and_branch_is_rejected(self) -> None:
        gh = FakeGH(
            pr={
                "number": 9,
                "state": "open",
                "merged": False,
                "title": "random",
                "body": "",
                "labels": [],
                "head": {"sha": HEAD_SHA, "ref": "random-branch",
                         "repo": {"full_name": REPO}},
                "base": {"sha": BASE_SHA, "ref": "main",
                         "repo": {"full_name": REPO}},
            }
        )
        llm, calls = self._llm("approve")
        result = meta_review.review_pull(
            gh, repo=REPO, pr_number=9, review_api_key="secret", llm=llm,
        )
        self.assertEqual(result["conclusion"], "failure")
        self.assertEqual(calls, [])

    def test_detect_mode(self) -> None:
        meta = make_pr()
        kernel = make_kernel_pr()
        self.assertEqual(meta_review.detect_mode(meta, {"harness:meta-edit"}), "meta-edit")
        self.assertEqual(meta_review.detect_mode(kernel, set()), "kernel")
        with self.assertRaises(meta_review.ReviewError):
            meta_review.detect_mode(
                make_kernel_pr(
                    head={"sha": HEAD_SHA, "ref": "misc", "repo": {"full_name": KERNEL_REPO}}
                ),
                set(),
            )

    def test_extract_issue_number(self) -> None:
        self.assertEqual(
            meta_review.extract_issue_number(make_kernel_pr()), 42
        )
        self.assertEqual(
            meta_review.extract_issue_number(
                make_kernel_pr(body="no link")
            ),
            42,  # fallback на ветку
        )
        self.assertIsNone(
            meta_review.extract_issue_number(
                make_kernel_pr(
                    body="no link",
                    head={"sha": HEAD_SHA, "ref": "main", "repo": {"full_name": KERNEL_REPO}},
                )
            )
        )

    def test_meta_edit_path_unchanged(self) -> None:
        # Контрольная группа: meta-edit путь по-прежнему требует урок.
        gh = FakeGH(pr=make_pr(body="no lesson here"))
        llm, calls = self._llm("approve")
        result = meta_review.review_pull(
            gh, repo=REPO, pr_number=7, review_api_key="secret", llm=llm,
        )
        self.assertEqual(result["conclusion"], "failure")
        self.assertEqual(calls, [])
        self.assertEqual(result["mode"], "meta-edit")


if __name__ == "__main__":
    unittest.main()
