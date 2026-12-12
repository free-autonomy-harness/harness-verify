#!/usr/bin/env python3
"""P-H2.7b: независимый LLM-ревьюер meta-edit и kernel PR.

Ревьюер живёт во внешнем репозитории проверяющего, куда у ворка агента нет
пути. Он читает diff PR и публикует check run ``meta-review`` на head SHA PR.
Два режима (выбор по самому PR, без параметров):

- **meta-edit** (label ``harness:meta-edit``): читает урок-источник
  (lesson id из тела PR + снимок ``memory/published.json`` в
  work-репозитории), ровно один файл из allow-list;
- **kernel** (ветка ``harness/issue-*``, без meta-edit label): kernel PR в
  kernel repo — multi-file разрешён, урок не требуется; diff проверяется
  на соответствие задаче из issue (body PR → ``issues/<n>`` → issue в том же
  репозитории) и на безопасность (immune-пути ``manage-settings/`` и
  ``verify/`` запрещены).

Fail-closed по всем фронтам:

- нет ``REVIEW_API_KEY`` → conclusion ``failure`` + комментарий
  «reviewer unavailable»; approve без ключа невозможен;
- непарсимый/пустой ответ LLM → ``failure``;
- guard- провал (label, allow-list, immune-пути, lesson/issue) → ``failure``
  с причиной;
- любой сбой до вердикта → ``failure`` (никаких «мягких» success);
- вердикт LLM — единственный путь к ``success``.

Контракт с доверенным merger'ом (``fah-manage-settings``): merger требует, чтобы
check run ``meta-review`` на том же head SHA был ``success`` и создан строго
App'ом ревьюера (merger аутентифицирует вердикт по App id), поэтому
``meta-review`` на новом head после rebase нужно ставить заново.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PROMPT_PATH = ROOT / "review" / "meta_review_prompt.md"
KERNEL_PROMPT_PATH = ROOT / "review" / "kernel_review_prompt.md"
TARGET_REGISTER_PROMPT_PATH = ROOT / "review" / "target_register_review_prompt.md"

NVIDIA_URL = "https://integrate.api.nvidia.com/v1/chat/completions"
DEFAULT_MODEL = "moonshotai/kimi-k3.1-pro"
CHECK_RUN_NAME = "meta-review"
PR_LABEL = "harness:meta-edit"

# Allow-list P-H2.5: только literal exact paths относительно корня
# target-репозитория (именно так их отдаёт GitHub PR files API). Никакой
# нормализации/алиасов — иначе два разных файла сводятся к одному имени
# allow-list'а (path-alias bypass).
ALLOWED_FILES = frozenset({"scripts/prompt.md", "memory/playbook.md"})

MAX_DIFF_CHARS = 60_000
MAX_LESSON_CHARS = 16_000
MAX_BODY_CHARS = 4_000
MAX_REASONS = 5
MAX_REASON_CHARS = 300
API_TIMEOUT = 60
# Большой kernel diff + reasoning-модель не укладывается в 180 с (живой факт
# 2026-12-11, PR#59: read timeout и на minimax, и на glm). 10 минут в пределах
# 20-минутного job; prompt лучше меньше, но обрывать review нельзя.
LLM_TIMEOUT = 600
USER_AGENT = "harness-meta-review/1.0"

_LESSON_ID_RE = re.compile(r"Lesson id:\s*`([^`]+)`")
_LESSON_ID_FALLBACK_RE = re.compile(
    r"lesson[_ ]?id[\"']?\s*[:=]\s*[\"']?([A-Za-z0-9_.\-]+)", re.IGNORECASE
)

# Kernel PR (kernel repo харнеса): ветка задачи, immune-пути, issue в PR body.
_KERNEL_BRANCH_RE = re.compile(r"^harness/issue-\d+(-[A-Za-z0-9_.-]+)*$")
_TARGET_REGISTER_BRANCH_RE = re.compile(r"^harness/target-register/([a-z0-9-]+)$")
_ISSUE_REF_RE = re.compile(r"issues/(\d+)")
_KERNEL_ISSUE_BRANCH_RE = re.compile(r"^harness/issue-(\d+)")
# Immune-пути (manage-settings/, verify/) — kernel PR не должен их трогать;
# дублирует одноимённый гейт merger'а (defense in depth).
_IMMUNE_PATH_EXACT = frozenset({"manage-settings", "verify"})
_IMMUNE_PATH_PREFIXES = ("manage-settings/", "verify/")


class ReviewError(RuntimeError):
    """Ошибка ревьюера: вердикт fail-closed (failure)."""


class GitHubError(RuntimeError):
    def __init__(self, status: int, body: str, url: str = "") -> None:
        self.status = status
        self.body = body
        self.url = url
        super().__init__(f"GitHub API {status} for {url}: {body[:400]}")


class GitHub:
    """Минимальный REST-клиент GitHub (только stdlib)."""

    def __init__(self, token: str) -> None:
        self.token = (token or "").strip()

    def request(
        self,
        method: str,
        path: str,
        data: Any = None,
        *,
        accept: str = "application/vnd.github+json",
        raw: bool = False,
    ) -> Any:
        url = path if path.startswith("http") else "https://api.github.com" + path
        headers = {
            "Accept": accept,
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": USER_AGENT,
        }
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        body = None
        if data is not None:
            body = json.dumps(data).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=body, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=API_TIMEOUT) as resp:
                payload = resp.read()
        except urllib.error.HTTPError as exc:
            raise GitHubError(
                exc.code, exc.read().decode("utf-8", "replace"), url
            ) from exc
        except urllib.error.URLError as exc:
            raise ReviewError(f"network error for {url}: {exc.reason}") from exc
        if raw:
            return payload.decode("utf-8", "replace")
        if not payload:
            return None
        try:
            return json.loads(payload)
        except json.JSONDecodeError as exc:
            raise ReviewError(f"invalid JSON from {url}: {payload[:200]!r}") from exc

    def get(self, path: str) -> Any:
        return self.request("GET", path)

    def post(self, path: str, data: Any = None) -> Any:
        return self.request("POST", path, data)

    def get_pull(self, repo: str, number: int) -> dict[str, Any]:
        data = self.get(f"/repos/{repo}/pulls/{number}")
        if not isinstance(data, dict):
            raise ReviewError(f"unexpected PR payload for {repo}#{number}")
        return data

    def get_pull_files(self, repo: str, number: int) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        page = 1
        while True:
            data = self.get(
                f"/repos/{repo}/pulls/{number}/files?per_page=100&page={page}"
            )
            if not isinstance(data, list):
                raise ReviewError("GitHub returned a non-list PR files payload")
            out.extend(item for item in data if isinstance(item, dict))
            if len(data) < 100:
                break
            page += 1
        return out

    def get_issue(self, repo: str, number: int) -> dict[str, Any]:
        data = self.get(f"/repos/{repo}/issues/{number}")
        if not isinstance(data, dict):
            raise ReviewError(f"unexpected issue payload for {repo}#{number}")
        return data

    def get_pull_diff(self, repo: str, number: int) -> str:
        return self.request(
            "GET",
            f"/repos/{repo}/pulls/{number}",
            accept="application/vnd.github.diff",
            raw=True,
        )

    def get_file_text(self, repo: str, path: str, ref: str) -> str:
        quoted = urllib.parse.quote(path, safe="/")
        data = self.get(
            f"/repos/{repo}/contents/{quoted}?ref={urllib.parse.quote(ref, safe='')}"
        )
        if not isinstance(data, dict):
            raise ReviewError(f"unexpected contents payload for {path}")
        content = data.get("content")
        if not isinstance(content, str):
            raise ReviewError(f"file {path} has no inline content (too large?)")
        encoding = str(data.get("encoding") or "base64")
        if encoding == "base64":
            try:
                return base64.b64decode(content).decode("utf-8", "replace")
            except (ValueError, TypeError) as exc:
                raise ReviewError(f"cannot decode {path}: {exc}") from exc
        return content

    def create_check_run(
        self,
        repo: str,
        head_sha: str,
        *,
        conclusion: str,
        title: str,
        summary: str,
        details_url: str = "",
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "name": CHECK_RUN_NAME,
            "head_sha": head_sha,
            "status": "completed",
            "conclusion": conclusion,
            "output": {
                "title": title[:255],
                "summary": summary[:60_000],
            },
        }
        if details_url:
            payload["details_url"] = details_url
        data = self.post(f"/repos/{repo}/check-runs", payload)
        return data if isinstance(data, dict) else {}

    def comment(self, repo: str, number: int, body: str) -> None:
        self.post(f"/repos/{repo}/issues/{number}/comments", {"body": body})


# --------------------------------------------------------------------- guards
def normalize_repo_path(raw: str) -> str:
    """Валидировать literal path без какой-либо нормализации.

    GitHub отдаёт пути относительно корня репозитория; разрешены только
    аккуратные относительные пути, совпадающие с allow-list'ом символ в
    символ. Backslash, whitespace, ``./``, ``//`` и прочие алиасы — reject
    (fail-closed), а не «приведение к канону».
    """
    path = str(raw or "")
    if path != path.strip():
        raise ReviewError(f"unsafe file path {raw!r}")
    if "\\" in path or path.startswith("/") or path.startswith("./"):
        raise ReviewError(f"unsafe file path {raw!r}")
    parts = path.split("/")
    if not parts or any(part in ("", ".", "..") for part in parts):
        raise ReviewError(f"unsafe file path {raw!r}")
    return path


def check_allow_list(files: list[str]) -> str:
    """Fail-closed: ровно один RAW файл из allow-list мета-редактора.

    Без дедупликации нормализованных имён: два разных реальных файла — это
    два файла, даже если их «нормализованные» имена совпали бы.
    """
    if not files:
        raise ReviewError("PR has no changed files")
    if len(files) != 1:
        raise ReviewError(
            "meta-edit must change exactly one file; PR changes "
            + ", ".join(files)
        )
    target = normalize_repo_path(files[0])
    if target not in ALLOWED_FILES:
        raise ReviewError(
            f"path {target!r} is outside the meta-edit allow-list "
            f"({', '.join(sorted(ALLOWED_FILES))})"
        )
    return target


def parse_lesson_id(body: str) -> str | None:
    """Извлечь id урока-источника из тела PR (контракт мета-редактора)."""
    text = str(body or "")
    match = _LESSON_ID_RE.search(text)
    if match:
        return match.group(1).strip() or None
    match = _LESSON_ID_FALLBACK_RE.search(text)
    if match:
        return match.group(1).strip() or None
    return None


def find_lesson(snapshot: Any, lesson_id: str) -> dict[str, Any] | None:
    lessons = snapshot.get("lessons") if isinstance(snapshot, dict) else None
    if not isinstance(lessons, list):
        raise ReviewError("published snapshot must contain a lessons list")
    for item in lessons:
        if isinstance(item, dict) and str(item.get("id") or "") == lesson_id:
            return item
    return None


# ---------------------------------------------------------------- kernel mode
def detect_mode(pr: dict[str, Any], labels: set[str]) -> str:
    """Режим ревью: ``meta-edit`` (старое поведение) или ``kernel``.

    - meta-edit: PR несёт label ``harness:meta-edit`` — старые жёсткие гейты
      (ровно один файл из allow-list + урок из published.json);
    - kernel: PR из ветки ``harness/issue-*`` без meta-edit label — общий
      diff-ревью против задачи из issue (multi-file, без урока);
    - target-register: автоматический PR ``harness/target-register/<alias>``
      проходит тот же issue-based review, но детерминированно ограничен одним
      манифестом ``targets/<alias>.yml``;
    - иначе PR не является предметом этого ревьюера — fail-closed.
    """
    if PR_LABEL in labels:
        return "meta-edit"
    head_ref = str((pr.get("head") or {}).get("ref") or "")
    if _KERNEL_BRANCH_RE.fullmatch(head_ref):
        return "kernel"
    if _TARGET_REGISTER_BRANCH_RE.fullmatch(head_ref):
        return "target-register"
    raise ReviewError(
        f"PR is neither a meta-edit (label {PR_LABEL!r}) nor a kernel PR "
        f"(branch {head_ref or '?'!r} must match harness/issue-* or "
        "harness/target-register/<alias>)"
    )


def check_kernel_files(files: list[str]) -> None:
    """Kernel PR: multi-file разрешён, immune-пути — запрещены."""
    if not files:
        raise ReviewError("PR has no changed files")
    offenders: list[str] = []
    for raw in files:
        name = normalize_repo_path(raw)
        lowered = name.lower()
        if lowered in _IMMUNE_PATH_EXACT or any(
            lowered.startswith(prefix) for prefix in _IMMUNE_PATH_PREFIXES
        ):
            offenders.append(name)
    if offenders:
        raise ReviewError(
            "PR touches immune paths (manage-settings/, verify/): "
            + ", ".join(sorted(offenders))
        )


def check_target_register_files(pr: dict[str, Any], files: list[str]) -> None:
    """Target-register: ровно один манифест, выведенный из имени ветки."""
    ref = str((pr.get("head") or {}).get("ref") or "")
    match = _TARGET_REGISTER_BRANCH_RE.fullmatch(ref)
    if not match:
        raise ReviewError("target-register file guard called for a non-target-register PR")
    expected = f"targets/{match.group(1)}.yml"
    if len(files) != 1 or normalize_repo_path(files[0]) != expected:
        raise ReviewError(
            f"target-register PR must change exactly {expected!r}; got {files!r}"
        )


def extract_issue_number(pr: dict[str, Any]) -> int | None:
    """Номер issue из body (``issues/<n>``) или из имени ветки."""
    body = str(pr.get("body") or "")
    match = _ISSUE_REF_RE.search(body)
    if match:
        try:
            return int(match.group(1))
        except ValueError:
            return None
    ref = str((pr.get("head") or {}).get("ref") or "")
    match = _KERNEL_ISSUE_BRANCH_RE.match(ref)
    if match:
        return int(match.group(1))
    return None


# ------------------------------------------------------------------------ LLM
def build_prompt(
    template: str,
    *,
    lesson: dict[str, Any],
    diff: str,
    title: str,
    body: str,
) -> str:
    lesson_json = json.dumps(lesson, ensure_ascii=False, indent=2)
    if len(lesson_json) > MAX_LESSON_CHARS:
        lesson_json = lesson_json[:MAX_LESSON_CHARS] + "\n... (обрезано)"
    diff_text = diff or ""
    if len(diff_text) > MAX_DIFF_CHARS:
        diff_text = diff_text[:MAX_DIFF_CHARS] + "\n... (diff обрезан)"
    return (
        template.replace("{{LESSON_JSON}}", lesson_json)
        .replace("{{DIFF}}", diff_text)
        .replace("{{PR_TITLE}}", str(title or "")[:500])
        .replace("{{PR_BODY}}", str(body or "")[:MAX_BODY_CHARS])
    )


def build_kernel_prompt(
    template: str,
    *,
    issue_title: str,
    issue_body: str,
    diff: str,
    title: str,
    body: str,
) -> str:
    issue_text = f"{issue_title}\n\n{issue_body}".strip()
    if len(issue_text) > MAX_LESSON_CHARS:
        issue_text = issue_text[:MAX_LESSON_CHARS] + "\n... (обрезано)"
    diff_text = diff or ""
    if len(diff_text) > MAX_DIFF_CHARS:
        diff_text = diff_text[:MAX_DIFF_CHARS] + "\n... (diff обрезан)"
    return (
        template.replace("{{ISSUE}}", issue_text)
        .replace("{{DIFF}}", diff_text)
        .replace("{{PR_TITLE}}", str(title or "")[:500])
        .replace("{{PR_BODY}}", str(body or "")[:MAX_BODY_CHARS])
    )


def build_target_register_prompt(
    template: str,
    *,
    issue_title: str,
    issue_body: str,
    diff: str,
    title: str,
    body: str,
    alias: str,
) -> str:
    issue_text = f"{issue_title}\n\n{issue_body}".strip()
    if len(issue_text) > MAX_LESSON_CHARS:
        issue_text = issue_text[:MAX_LESSON_CHARS] + "\n... (обрезано)"
    diff_text = diff or ""
    if len(diff_text) > MAX_DIFF_CHARS:
        diff_text = diff_text[:MAX_DIFF_CHARS] + "\n... (diff обрезан)"
    return (
        template.replace("{{ISSUE}}", issue_text)
        .replace("{{DIFF}}", diff_text)
        .replace("{{PR_TITLE}}", str(title or "")[:500])
        .replace("{{PR_BODY}}", str(body or "")[:MAX_BODY_CHARS])
        .replace("{{ALIAS}}", alias)
    )


def call_nvidia(
    api_key: str,
    *,
    prompt: str,
    model: str = DEFAULT_MODEL,
    timeout: int = LLM_TIMEOUT,
) -> str:
    """Один вызов NVIDIA chat-completions; возвращает текст ответа."""
    if not api_key:
        raise ReviewError("REVIEW_API_KEY is not set")
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        # Reasoning-модели (kimi/minimax) расходуют токены на размышление:
        # при 2048 финальный ответ остаётся пустым (живой факт 2026-12-08,
        # verdict "unavailable: NVIDIA API returned an empty answer" на обеих
        # моделях). В run_chain для тех же моделей max_tokens=16384.
        # 2026-12-11 (kernel PR#59): и 8192 мало — finish_reason=length при
        # живом reasoning_content, поэтому держим тот же лимит, что run_chain.
        "max_tokens": 16384,
    }
    req = urllib.request.Request(
        NVIDIA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": USER_AGENT,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")
        raise ReviewError(f"NVIDIA API {exc.code}: {body[:300]}") from exc
    except urllib.error.URLError as exc:
        raise ReviewError(f"NVIDIA API unavailable: {exc.reason}") from exc
    except json.JSONDecodeError as exc:
        raise ReviewError(f"NVIDIA API returned invalid JSON: {exc}") from exc
    choices = data.get("choices") or [{}]
    message = choices[0].get("message") or {}
    content = str(message.get("content") or "").strip()
    if not content:
        finish = str(choices[0].get("finish_reason") or "")
        if finish == "length" or message.get("reasoning_content"):
            raise ReviewError(
                "NVIDIA API: модель не выдала финальный ответ "
                f"(finish_reason={finish or 'unknown'}, есть reasoning_content) — "
                "увеличьте max_tokens или используйте модель без длинного рассуждения"
            )
        raise ReviewError("NVIDIA API returned an empty answer")
    return content


def parse_verdict(content: str) -> tuple[str, list[str]]:
    """Разобрать ответ LLM в (verdict, reasons). Fail-closed при мусоре."""
    text = str(content or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        raise ReviewError("reviewer answer is not a JSON object")
    try:
        payload = json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        raise ReviewError(f"reviewer answer is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise ReviewError("reviewer answer is not a JSON object")
    verdict = str(payload.get("verdict") or "").strip().lower()
    if verdict not in ("approve", "reject"):
        raise ReviewError(f"reviewer verdict {verdict!r} is not approve/reject")
    raw_reasons = payload.get("reasons")
    if isinstance(raw_reasons, str):
        raw_reasons = [raw_reasons]
    if not isinstance(raw_reasons, list) or not raw_reasons:
        raise ReviewError("reviewer answer has no reasons")
    reasons: list[str] = []
    for item in raw_reasons:
        text_reason = str(item).strip()
        if not text_reason:
            continue
        reasons.append(text_reason[:MAX_REASON_CHARS])
        if len(reasons) >= MAX_REASONS:
            break
    if not reasons:
        raise ReviewError("reviewer answer has no usable reasons")
    return verdict, reasons


# ------------------------------------------------------------------- verdicts
def format_comment(
    *,
    verdict: str,
    reasons: list[str],
    lesson_id: str,
    head_sha: str,
    run_url: str = "",
    mode: str = "meta-edit",
) -> str:
    title = {
        "approve": "meta-review: approve",
        "reject": "meta-review: reject",
        "unavailable": "meta-review: reviewer unavailable",
    }.get(verdict, "meta-review")
    subject = (
        f"- Issue: `{lesson_id or 'unknown'}`"
        if mode == "kernel"
        else f"- Lesson id: `{lesson_id or 'unknown'}`"
    )
    lines = [
        f"## {title}",
        "",
        f"- Mode: `{mode}`",
        subject,
        f"- Head SHA: `{head_sha}`",
        f"- Verdict: `{verdict}`",
        "",
        "Причины:",
    ]
    for reason in reasons:
        lines.append(f"- {reason}")
    if run_url:
        lines.extend(["", f"_Прогон: {run_url}_"])
    lines.append("")
    return "\n".join(lines)


def _publish(
    gh: GitHub,
    *,
    repo: str,
    pr_number: int,
    head_sha: str,
    result: dict[str, Any],
    run_url: str,
) -> dict[str, Any]:
    """Опубликовать комментарий и check run по готовому вердикту."""
    mode = str(result.get("mode") or "meta-edit")
    subject = (
        f"issue #{result.get('issue')}"
        if mode in ("kernel", "target-register")
        else str(result.get("lesson_id") or "")
    )
    comment_body = format_comment(
        verdict=str(result.get("verdict") or "reject"),
        reasons=list(result.get("reasons") or []),
        lesson_id=subject,
        head_sha=head_sha,
        run_url=run_url,
        mode=mode,
    )
    result["comment"] = comment_body
    try:
        gh.comment(repo, pr_number, comment_body)
        result["comment_posted"] = True
    except Exception as exc:  # noqa: BLE001 — комментарий не должен ломать вердикт
        print(f"meta_review: cannot comment PR #{pr_number}: {exc}", file=sys.stderr)
        result["comment_error"] = f"{type(exc).__name__}: {str(exc)[:200]}"

    summary = "\n".join(f"- {reason}" for reason in result.get("reasons") or []) or "- (без причин)"
    verdict = str(result.get("verdict") or "reject")
    gh.create_check_run(
        repo,
        head_sha,
        conclusion=str(result.get("conclusion") or "failure"),
        title=(
            f"meta-review: {verdict}"
            if verdict != "unavailable"
            else "meta-review: reviewer unavailable"
        ),
        summary=(
            f"{'Issue' if mode in ('kernel', 'target-register') else 'Lesson'}: "
            f"`{subject or 'unknown'}`\n\n"
            f"Verdict: `{verdict}`\n\n{summary}"
        ),
        details_url=run_url,
    )
    result["check_posted"] = True
    return result


def review_pull(
    gh: GitHub,
    *,
    repo: str,
    pr_number: int,
    head_sha_hint: str = "",
    review_api_key: str = "",
    model: str = DEFAULT_MODEL,
    run_url: str = "",
    prompt_template: str | None = None,
    llm: Any = call_nvidia,
) -> dict[str, Any]:
    """Провести ревью PR и опубликовать вердикт (check run + комментарий).

    Любой отказ (guard, LLM, парсинг) даёт conclusion ``failure``; approve
    возможен только при успешном вердикте LLM ``approve``.
    """
    result: dict[str, Any] = {
        "repo": repo,
        "pr": pr_number,
        "verdict": "reject",
        "conclusion": "failure",
        "reasons": [],
        "lesson_id": "",
        "issue": None,
        "mode": "meta-edit",
        "head_sha": "",
        "check_posted": False,
        "comment_posted": False,
        "model": model,
    }

    # Единственный шаг, который может поднять наружу: PR недоступен целиком.
    pr = gh.get_pull(repo, pr_number)
    head = pr.get("head") or {}
    base = pr.get("base") or {}
    head_sha = str(head.get("sha") or "")
    result["head_sha"] = head_sha
    result["base_sha"] = str(base.get("sha") or "")
    if not head_sha:
        raise ReviewError("PR has no head SHA")

    try:
        if head_sha_hint and head_sha_hint != head_sha:
            # Событие устарело (PR перезапушен после label/dispatch). Check run
            # всё равно ставим на актуальный head PR: merger смотрит именно его.
            raise ReviewError(
                "head SHA mismatch: event says "
                f"{head_sha_hint[:12]}, PR head is {head_sha[:12]}"
            )
        if str(pr.get("state") or "") != "open":
            raise ReviewError(f"PR is not open (state={pr.get('state')})")

        labels = {
            str(item.get("name") or "")
            for item in (pr.get("labels") or [])
            if isinstance(item, dict)
        }
        result["labels"] = sorted(labels)
        mode = detect_mode(pr, labels)
        result["mode"] = mode

        files_raw = gh.get_pull_files(repo, pr_number)
        file_names = [str(item.get("filename") or "") for item in files_raw]
        result["files"] = file_names
        body = str(pr.get("body") or "")

        if mode == "target-register":
            check_kernel_files(file_names)
            check_target_register_files(pr, file_names)
            issue_number = extract_issue_number(pr)
            if issue_number is None:
                raise ReviewError(
                    "target-register PR: cannot determine issue number "
                    "(body must link the repository-creation issue)"
                )
            result["issue"] = issue_number
            try:
                issue = gh.get_issue(repo, issue_number)
            except Exception as exc:
                raise ReviewError(
                    f"target-register PR: cannot fetch issue #{issue_number}: {exc}"
                ) from exc
            if str(issue.get("pull_request") or ""):
                raise ReviewError(
                    f"target-register PR: #{issue_number} is a pull request, not an issue"
                )
            issue_title = str(issue.get("title") or "")
            issue_body = str(issue.get("body") or "")
            diff = gh.get_pull_diff(repo, pr_number)
            if not diff.strip():
                raise ReviewError("PR diff is empty")
            alias = _TARGET_REGISTER_BRANCH_RE.fullmatch(
                str(head.get("ref") or "")
            ).group(1)  # detect_mode уже подтвердил формат ветки
            template = (
                prompt_template
                if prompt_template is not None
                else TARGET_REGISTER_PROMPT_PATH.read_text(encoding="utf-8")
            )
            prompt = build_target_register_prompt(
                template,
                issue_title=issue_title,
                issue_body=issue_body,
                diff=diff,
                title=str(pr.get("title") or ""),
                body=body,
                alias=alias,
            )
        elif mode == "kernel":
            check_kernel_files(file_names)
            issue_number = extract_issue_number(pr)
            if issue_number is None:
                raise ReviewError(
                    "kernel PR: cannot determine issue number "
                    "(no issues/<n> link in body and branch is not harness/issue-<n>)"
                )
            result["issue"] = issue_number
            try:
                issue = gh.get_issue(repo, issue_number)
            except Exception as exc:
                raise ReviewError(
                    f"kernel PR: cannot fetch issue #{issue_number}: {exc}"
                ) from exc
            if str(issue.get("pull_request") or ""):
                raise ReviewError(f"kernel PR: #{issue_number} is a pull request, not an issue")
            issue_title = str(issue.get("title") or "")
            issue_body = str(issue.get("body") or "")
            diff = gh.get_pull_diff(repo, pr_number)
            if not diff.strip():
                raise ReviewError("PR diff is empty")
            template = (
                prompt_template
                if prompt_template is not None
                else KERNEL_PROMPT_PATH.read_text(encoding="utf-8")
            )
            prompt = build_kernel_prompt(
                template,
                issue_title=issue_title,
                issue_body=issue_body,
                diff=diff,
                title=str(pr.get("title") or ""),
                body=body,
            )
        else:
            check_allow_list(file_names)

            lesson_id = parse_lesson_id(body) or ""
            result["lesson_id"] = lesson_id
            if not lesson_id:
                raise ReviewError("PR body does not reference a lesson id")

            ref = result["base_sha"] or "main"
            snapshot_text = gh.get_file_text(repo, "memory/published.json", ref)
            try:
                snapshot = json.loads(snapshot_text)
            except json.JSONDecodeError as exc:
                raise ReviewError(f"published snapshot is not valid JSON: {exc}") from exc
            lesson = find_lesson(snapshot, lesson_id)
            if lesson is None:
                raise ReviewError(f"lesson {lesson_id!r} not found in published snapshot")

            diff = gh.get_pull_diff(repo, pr_number)
            if not diff.strip():
                raise ReviewError("PR diff is empty")

            template = (
                prompt_template
                if prompt_template is not None
                else PROMPT_PATH.read_text(encoding="utf-8")
            )
            prompt = build_prompt(
                template,
                lesson=lesson,
                diff=diff,
                title=str(pr.get("title") or ""),
                body=body,
            )

        if not review_api_key.strip():
            result["verdict"] = "unavailable"
            result["reasons"] = ["reviewer unavailable: REVIEW_API_KEY is not set"]
            result["unavailable"] = True
        else:
            try:
                answer = llm(review_api_key, prompt=prompt, model=model)
                verdict, reasons = parse_verdict(answer)
            except ReviewError as exc:
                result["verdict"] = "unavailable"
                result["reasons"] = [f"reviewer unavailable: {exc}"]
                result["unavailable"] = True
            except Exception as exc:  # noqa: BLE001 — любой сбой LLM = failure
                result["verdict"] = "unavailable"
                result["reasons"] = [
                    f"reviewer unavailable: {type(exc).__name__}: {str(exc)[:200]}"
                ]
                result["unavailable"] = True
            else:
                result["verdict"] = verdict
                result["reasons"] = reasons
                result["conclusion"] = "success" if verdict == "approve" else "failure"
    except ReviewError as exc:
        result["verdict"] = "reject"
        result["conclusion"] = "failure"
        result["reasons"] = [str(exc)]

    return _publish(
        gh,
        repo=repo,
        pr_number=pr_number,
        head_sha=head_sha,
        result=result,
        run_url=run_url,
    )


def post_failure_check(
    gh: GitHub,
    *,
    repo: str,
    head_sha: str,
    reason: str,
    pr_number: int | None = None,
    run_url: str = "",
) -> dict[str, Any]:
    """Fail-closed fallback: check run ``failure`` + комментарий (если можно)."""
    result: dict[str, Any] = {
        "repo": repo,
        "pr": pr_number,
        "verdict": "unavailable",
        "conclusion": "failure",
        "reasons": [reason],
        "lesson_id": "",
        "head_sha": head_sha,
        "check_posted": False,
        "comment_posted": False,
    }
    if pr_number:
        body = format_comment(
            verdict="unavailable",
            reasons=[reason],
            lesson_id="",
            head_sha=head_sha,
            run_url=run_url,
        )
        try:
            gh.comment(repo, pr_number, body)
            result["comment_posted"] = True
        except Exception as exc:  # noqa: BLE001
            print(f"meta_review: cannot comment PR #{pr_number}: {exc}", file=sys.stderr)
            result["comment_error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
    gh.create_check_run(
        repo,
        head_sha,
        conclusion="failure",
        title="meta-review: reviewer unavailable",
        summary=reason,
        details_url=run_url,
    )
    result["check_posted"] = True
    return result


def _write_output(name: str, value: str) -> None:
    output_path = os.environ.get("GITHUB_OUTPUT")
    if not output_path:
        return
    try:
        with open(output_path, "a", encoding="utf-8") as fh:
            fh.write(f"{name}={value}\n")
    except OSError as exc:
        print(f"meta_review: cannot write GITHUB_OUTPUT: {exc}", file=sys.stderr)


def _write_result(path: str | None, result: dict[str, Any]) -> None:
    if not path:
        return
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, help="owner/<work-repo>")
    parser.add_argument("--pr", type=int, default=0, help="номер PR")
    parser.add_argument("--head-sha", default="", help="ожидаемый head SHA PR")
    parser.add_argument("--run-url", default="", help="ссылка на прогон workflow")
    parser.add_argument("--out", default="", help="куда писать JSON-результат")
    parser.add_argument("--model", default=os.environ.get("REVIEW_MODEL", DEFAULT_MODEL))
    parser.add_argument(
        "--post-failure",
        action="store_true",
        help="fallback-режим: поставить failure check run без ревью",
    )
    parser.add_argument("--reason", default="meta-review did not complete")
    args = parser.parse_args(argv)

    token = os.environ.get("GH_TOKEN", "").strip()
    if not token:
        print("error: GH_TOKEN is required", file=sys.stderr)
        return 2
    gh = GitHub(token)
    review_api_key = os.environ.get("REVIEW_API_KEY", "")

    if args.post_failure:
        if not args.head_sha:
            print("error: --head-sha is required for --post-failure", file=sys.stderr)
            return 2
        try:
            result = post_failure_check(
                gh,
                repo=args.repo,
                head_sha=args.head_sha,
                reason=args.reason,
                pr_number=args.pr or None,
                run_url=args.run_url,
            )
        except Exception as exc:  # noqa: BLE001
            print(
                f"meta_review: cannot post fallback check run: {exc}", file=sys.stderr
            )
            return 2
        _write_result(args.out, result)
        _write_output("check_posted", "true")
        _write_output("conclusion", "failure")
        print(json.dumps(result, ensure_ascii=False))
        return 0

    if not args.pr:
        print("error: --pr is required", file=sys.stderr)
        return 2

    try:
        result = review_pull(
            gh,
            repo=args.repo,
            pr_number=args.pr,
            head_sha_hint=args.head_sha,
            review_api_key=review_api_key,
            model=args.model,
            run_url=args.run_url,
        )
    except Exception as exc:  # noqa: BLE001 — любой сбой = failure, не success
        reason = f"reviewer unavailable: {type(exc).__name__}: {str(exc)[:300]}"
        print(f"meta_review: {reason}", file=sys.stderr)
        result = {
            "repo": args.repo,
            "pr": args.pr,
            "verdict": "unavailable",
            "conclusion": "failure",
            "reasons": [reason],
            "lesson_id": "",
            "head_sha": args.head_sha,
            "check_posted": False,
            "comment_posted": False,
            "error": reason,
        }
        if args.head_sha:
            try:
                fallback = post_failure_check(
                    gh,
                    repo=args.repo,
                    head_sha=args.head_sha,
                    reason=reason,
                    pr_number=args.pr,
                    run_url=args.run_url,
                )
                result["check_posted"] = fallback["check_posted"]
                result["comment_posted"] = fallback["comment_posted"]
            except Exception as fallback_exc:  # noqa: BLE001
                print(
                    f"meta_review: cannot post fallback check run: {fallback_exc}",
                    file=sys.stderr,
                )
        _write_output("check_posted", "true" if result["check_posted"] else "false")
        _write_output("conclusion", "failure")
        _write_result(args.out, result)
        print(json.dumps(result, ensure_ascii=False))
        return 2

    _write_output("check_posted", "true" if result.get("check_posted") else "false")
    _write_output("conclusion", str(result.get("conclusion") or "failure"))
    _write_result(args.out, result)
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
