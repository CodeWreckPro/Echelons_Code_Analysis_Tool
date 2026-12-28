from __future__ import annotations

import asyncio
import os
import re
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Literal, TypedDict
from urllib.parse import quote

import httpx
from fastmcp import FastMCP
from starlette.middleware.cors import CORSMiddleware

AnalysisMode = Literal["full", "stage1", "storytelling", "refactor"]
AnalysisView = Literal["full", "metrics", "codemap", "storytelling", "refactor"]

HEALTH_SECTIONS: tuple[str, ...] = (
    "metrics",
    "subsystem_health",
    "refactor_alerts",
    "risk_areas",
    "predictions",
    "bus_factor",
    "temporal_coupling",
    "test_coevolution",
    "danger_zone",
    "suggestions",
)

VIEW_TO_MODE: dict[AnalysisView, AnalysisMode] = {
    "full": "full",
    "metrics": "stage1",
    "codemap": "stage1",
    "storytelling": "storytelling",
    "refactor": "refactor",
}

GITHUB_REPO_URL_RE = re.compile(
    r"^https://github\.com/([a-zA-Z0-9._-]+)/([a-zA-Z0-9._-]+)$",
    re.IGNORECASE,
)
SAFE_SEGMENT_RE = re.compile(r"^[a-zA-Z0-9._-]+$")
COMMIT_SHA_RE = re.compile(r"^[a-fA-F0-9]{40}$")
DIGITS_RE = re.compile(r"^\d+$")
HTTP_TIMEOUT = httpx.Timeout(20.0, connect=10.0)


class ServerConfig(TypedDict):
    pat: str
    gh_owner: str
    gh_repo: str
    workflow_ref: str | None


class RepoTarget(TypedDict):
    owner: str
    repo: str
    clone_url: str


def _load_config() -> ServerConfig:
    pat = os.getenv("GITHUB_PAT", "").strip()
    gh_owner = os.getenv("GITHUB_OWNER", "").strip()
    gh_repo = os.getenv("GITHUB_REPO", "").strip()
    workflow_ref = os.getenv("GITHUB_REF", "").strip() or None
    if not pat or not gh_owner or not gh_repo:
        raise ValueError(
            "Vercel server is missing required environment variables "
            "(GITHUB_PAT, GITHUB_OWNER, or GITHUB_REPO)."
        )
    return {
        "pat": pat,
        "gh_owner": gh_owner,
        "gh_repo": gh_repo,
        "workflow_ref": workflow_ref,
    }


def _public_headers() -> dict[str, str]:
    return {
        "Accept": "application/vnd.github+json",
        "User-Agent": "echolens-mcp",
    }


def _auth_headers(pat: str) -> dict[str, str]:
    return {
        **_public_headers(),
        "Authorization": f"Bearer {pat}",
    }


def _parse_repo_url(repo_url: str) -> RepoTarget:
    cleaned = repo_url.strip().rstrip("/")
    if cleaned.endswith(".git"):
        cleaned = cleaned[:-4]
    cleaned = cleaned.rstrip("/")
    match = GITHUB_REPO_URL_RE.match(cleaned)
    if not match:
        raise ValueError(
            "Invalid GitHub repository URL. Expected https://github.com/owner/repo.git"
        )
    owner, repo = match.group(1), match.group(2)
    if ".." in owner or ".." in repo:
        raise ValueError("Invalid repository owner or name.")
    return {
        "owner": owner,
        "repo": repo,
        "clone_url": f"https://github.com/{owner}/{repo}.git",
    }


def _validate_owner_repo(owner: str, repo: str) -> tuple[str, str]:
    o = owner.strip()
    r = repo.strip()
    if not SAFE_SEGMENT_RE.match(o) or not SAFE_SEGMENT_RE.match(r) or ".." in o or ".." in r:
        raise ValueError("Invalid owner or repo parameter.")
    return o, r


def _parse_iso_ts(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _meta_has_mode(meta: dict[str, Any], mode: AnalysisMode) -> bool:
    raw_sections = meta.get("sections")
    if isinstance(raw_sections, dict):
        has_story = bool(raw_sections.get("storytelling"))
        has_refactor = bool(raw_sections.get("refactor"))
    else:
        legacy_ok = meta.get("ai_status") == "completed"
        has_story = legacy_ok
        has_refactor = legacy_ok

    if mode == "stage1":
        return True
    if mode == "storytelling":
        return has_story
    if mode == "refactor":
        return has_refactor
    return has_story and has_refactor


async def _resolve_gh_pages_sha(client: httpx.AsyncClient, cfg: ServerConfig) -> str:
    ref_resp = await client.get(
        f"https://api.github.com/repos/{cfg['gh_owner']}/{cfg['gh_repo']}"
        "/git/ref/heads/gh-pages",
        headers={**_auth_headers(cfg["pat"]), "Cache-Control": "no-cache"},
    )
    if ref_resp.status_code == 200:
        sha = str((ref_resp.json().get("object") or {}).get("sha") or "")
        if COMMIT_SHA_RE.match(sha):
            return sha
    return "gh-pages"


def _raw_url(
    cfg: ServerConfig, owner: str, repo: str, suffix: str, ref: str = "gh-pages"
) -> str:
    safe_ref = quote(ref, safe="")
    base = (
        f"https://raw.githubusercontent.com/{cfg['gh_owner']}/{cfg['gh_repo']}"
        f"/{safe_ref}/insights/{owner}/{repo}{suffix}"
    )
    if COMMIT_SHA_RE.match(ref):
        return base
    ts = int(time.time() * 1000)
    return f"{base}?t={ts}"


async def _fetch_json(client: httpx.AsyncClient, url: str) -> dict[str, Any] | None:
    resp = await client.get(url, headers={"Cache-Control": "no-cache"})
    if resp.status_code != 200:
        return None
    try:
        data = resp.json()
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


async def _fetch_target_head_sha(
    client: httpx.AsyncClient, cfg: ServerConfig, owner: str, repo: str
) -> str:
    headers = _public_headers()
    repo_resp = await client.get(f"https://api.github.com/repos/{owner}/{repo}", headers=headers)
    if repo_resp.status_code in (403, 429):
        headers = _auth_headers(cfg["pat"])
        repo_resp = await client.get(
            f"https://api.github.com/repos/{owner}/{repo}", headers=headers
        )

    if repo_resp.status_code == 404:
        raise ValueError("Public GitHub repository not found.")
    if repo_resp.status_code >= 400:
        raise RuntimeError(
            f"GitHub API error ({repo_resp.status_code}) while looking up {owner}/{repo}."
        )

    repo_data = repo_resp.json()
    if repo_data.get("private"):
        raise ValueError("Private repositories are not supported.")

    default_branch = str(repo_data.get("default_branch") or "main")
    branch_resp = await client.get(
        f"https://api.github.com/repos/{owner}/{repo}/commits/{quote(default_branch, safe='')}",
        headers=headers,
    )
    if branch_resp.status_code == 200:
        return str(branch_resp.json().get("sha") or "")
    return ""


async def _resolve_workflow_ref(client: httpx.AsyncClient, cfg: ServerConfig) -> str:
    if cfg["workflow_ref"]:
        return cfg["workflow_ref"]
    wf_resp = await client.get(
        f"https://api.github.com/repos/{cfg['gh_owner']}/{cfg['gh_repo']}",
        headers=_auth_headers(cfg["pat"]),
    )
    if wf_resp.status_code == 200:
        return str(wf_resp.json().get("default_branch") or "master")
    return "master"


async def _load_view_bundle(
    client: httpx.AsyncClient,
    cfg: ServerConfig,
    owner: str,
    repo: str,
    view: AnalysisView,
    sections: list[str] | None = None,
    ref: str = "gh-pages",
) -> dict[str, Any]:
    need_insights = view in ("full", "metrics", "storytelling", "refactor")
    need_suggestions = view in ("full", "metrics", "refactor")
    need_codemap = view in ("full", "codemap")

    tasks: list[Any] = [
        _fetch_json(client, _raw_url(cfg, owner, repo, ".json", ref=ref)) if need_insights else asyncio.sleep(0),
        _fetch_json(client, _raw_url(cfg, owner, repo, "-suggestions.json", ref=ref)) if need_suggestions else asyncio.sleep(0),
        _fetch_json(client, _raw_url(cfg, owner, repo, "-codemap.json", ref=ref)) if need_codemap else asyncio.sleep(0),
        _fetch_json(client, _raw_url(cfg, owner, repo, "-meta.json", ref=ref)),
    ]
    insights, suggestions, codemap, meta = await asyncio.gather(*tasks)

    repo_meta = {
        "owner": owner,
        "repo": repo,
        "head_sha": (meta or {}).get("head_sha", ""),
        "generated_at": (meta or {}).get("generated_at", ""),
        "ai_status": (meta or {}).get("ai_status", ""),
        "sections": (meta or {}).get("sections"),
    }

    if view == "full":
        return {
            "status": "cached",
            "view": "full",
            "meta": repo_meta,
            "insights": insights,
            "suggestions": suggestions,
            "codemap": codemap,
        }

    if view == "metrics":
        selected = (
            [s for s in sections if s in HEALTH_SECTIONS]
            if sections
            else list(HEALTH_SECTIONS)
        )
        if not selected:
            selected = list(HEALTH_SECTIONS)
        payload: dict[str, Any] = {}
        ins_dict = insights if isinstance(insights, dict) else {}
        for key in selected:
            if key == "suggestions":
                if isinstance(suggestions, dict):
                    payload["suggestions"] = {
                        "project_scope": suggestions.get("project_scope", []),
                        "subsystem_scope": suggestions.get("subsystem_scope", []),
                        "file_scope": [
                            item
                            for item in suggestions.get("file_scope", [])
                            if not (
                                isinstance(item, dict)
                                and isinstance(item.get("metadata"), dict)
                                and item["metadata"].get("source") == "gemini"
                            )
                        ],
                        "pattern_scope": suggestions.get("pattern_scope", []),
                    }
            elif key in ins_dict:
                payload[key] = ins_dict[key]
        return {
            "status": "cached",
            "view": "metrics",
            "meta": repo_meta,
            "data": payload,
        }

    if view == "codemap":
        cm_dict = codemap if isinstance(codemap, dict) else {}
        return {
            "status": "cached",
            "view": "codemap",
            "meta": repo_meta,
            "data": {
                "codemap": cm_dict.get("codemap"),
                "evolution_timeline": cm_dict.get("evolution_timeline", []),
            },
        }

    ins_ai = (insights or {}).get("ai", {}) if isinstance(insights, dict) else {}
    if view == "storytelling":
        return {
            "status": "cached",
            "view": "storytelling",
            "meta": repo_meta,
            "ai_status": ins_ai.get("status"),
            "error_message": ins_ai.get("error_message"),
            "model": (ins_ai.get("models_used") or {}).get("storytellingAndSummary"),
            "data": {
                "executive_summary": ins_ai.get("executive_summary"),
                "evolution_phases": ins_ai.get("evolution_phases", []),
                "commit_stories": ins_ai.get("commit_stories", []),
                "onboarding_guide": ins_ai.get("onboarding_guide", []),
            },
        }

    # view == "refactor"
    file_scope = (suggestions or {}).get("file_scope", []) if isinstance(suggestions, dict) else []
    return {
        "status": "cached",
        "view": "refactor",
        "meta": repo_meta,
        "ai_status": ins_ai.get("status"),
        "error_message": ins_ai.get("error_message"),
        "model": (ins_ai.get("models_used") or {}).get("refactorAndArchitecture"),
        "data": {
            "refactor_guides": ins_ai.get("refactor_guides", []),
            "file_suggestions": file_scope,
        },
    }


async def _ensure_or_dispatch(
    repo_url: str,
    mode: AnalysisMode,
    view: AnalysisView,
    sections: list[str] | None = None,
) -> dict[str, Any]:
    cfg = _load_config()
    target = _parse_repo_url(repo_url)
    owner, repo = target["owner"], target["repo"]

    async with httpx.AsyncClient(timeout=HTTP_TIMEOUT) as client:
        head_sha, gh_pages_sha = await asyncio.gather(
            _fetch_target_head_sha(client, cfg, owner, repo),
            _resolve_gh_pages_sha(client, cfg),
        )
        meta = await _fetch_json(
            client, _raw_url(cfg, owner, repo, "-meta.json", ref=gh_pages_sha)
        )
        if meta and head_sha and meta.get("head_sha") == head_sha and _meta_has_mode(meta, mode):
            return await _load_view_bundle(
                client, cfg, owner, repo, view, sections=sections, ref=gh_pages_sha
            )

        workflow_ref = await _resolve_workflow_ref(client, cfg)
        dispatched_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        request_id = str(uuid.uuid4())

        dispatch_resp = await client.post(
            f"https://api.github.com/repos/{cfg['gh_owner']}/{cfg['gh_repo']}"
            "/actions/workflows/generate-insights.yml/dispatches",
            headers={**_auth_headers(cfg["pat"]), "Content-Type": "application/json"},
            json={
                "ref": workflow_ref,
                "inputs": {
                    "repo_url": target["clone_url"],
                    "request_id": request_id,
                    "mode": mode,
                },
            },
        )
        if dispatch_resp.status_code >= 400:
            raise RuntimeError(
                f"Failed to dispatch GitHub Actions workflow ({dispatch_resp.status_code}): "
                f"{dispatch_resp.text[:300]}"
            )

        return {
            "status": "queued",
            "owner": owner,
            "repo": repo,
            "sha": head_sha,
            "mode": mode,
            "view": view,
            "request_id": request_id,
            "dispatched_at": dispatched_at,
            "next_step": (
                "Call get_analysis_status with owner, repo, request_id, dispatched_at, "
                f"and view='{view}' until status is 'cached'."
            ),
        }


mcp = FastMCP("EchoLens")


@mcp.tool()
async def get_repo_full_insights(repo_url: str) -> dict[str, Any]:
    """Analyze a public GitHub repo (Stage 1 + storytelling + refactor AI calls) or return cached full insights."""
    return await _ensure_or_dispatch(repo_url, mode="full", view="full")


@mcp.tool()
async def get_repo_health_and_metrics(
    repo_url: str,
    sections: list[str] | None = None,
) -> dict[str, Any]:
    """Get deterministic health, risk, coupling, bus factor, danger zone, and suggestions (Stage 1 only, 0 LLM calls).

    Optional `sections` filters the returned keys to save context: metrics, subsystem_health,
    refactor_alerts, risk_areas, predictions, bus_factor, temporal_coupling, test_coevolution,
    danger_zone, suggestions.
    """
    return await _ensure_or_dispatch(repo_url, mode="stage1", view="metrics", sections=sections)


@mcp.tool()
async def get_repo_codemap_and_evolution(repo_url: str) -> dict[str, Any]:
    """Get module dependency graph (nodes, links, connections) and commit evolution timeline (Stage 1 only, 0 LLM calls)."""
    return await _ensure_or_dispatch(repo_url, mode="stage1", view="codemap")


@mcp.tool()
async def get_repo_storytelling(repo_url: str) -> dict[str, Any]:
    """Get executive summary, evolution phases, commit stories, and onboarding guide (Stage 1 + storytelling LLM call only)."""
    return await _ensure_or_dispatch(repo_url, mode="storytelling", view="storytelling")


@mcp.tool()
async def get_repo_refactor_guide(repo_url: str) -> dict[str, Any]:
    """Get deep AI refactor guides and file-scope suggestions (Stage 1 + refactor LLM call only)."""
    return await _ensure_or_dispatch(repo_url, mode="refactor", view="refactor")


@mcp.tool()
async def get_analysis_status(
    owner: str,
    repo: str,
    request_id: str | None = None,
    run_id: str | None = None,
    dispatched_at: str | None = None,
    view: AnalysisView = "full",
    sections: list[str] | None = None,
) -> dict[str, Any]:
    """Poll a queued analysis job by request_id or run_id. Once published to gh-pages, returns the requested view slice."""
    cfg = _load_config()
    safe_owner, safe_repo = _validate_owner_repo(owner, repo)
    safe_run_id = run_id.strip() if run_id and DIGITS_RE.match(run_id.strip()) else ""
    safe_request_id = request_id.strip() if request_id else ""
    gh_headers = _auth_headers(cfg["pat"])

    async with httpx.AsyncClient(timeout=HTTP_TIMEOUT) as client:
        latest: dict[str, Any] | None = None

        if safe_run_id:
            single_resp = await client.get(
                f"https://api.github.com/repos/{cfg['gh_owner']}/{cfg['gh_repo']}"
                f"/actions/runs/{safe_run_id}",
                headers=gh_headers,
            )
            if single_resp.status_code == 200:
                latest = single_resp.json()
            elif single_resp.status_code != 404:
                return {
                    "status": "queued",
                    "step_label": "Waiting for GitHub Actions...",
                    "run_id": safe_run_id,
                }

        if latest is None:
            runs_resp = await client.get(
                f"https://api.github.com/repos/{cfg['gh_owner']}/{cfg['gh_repo']}"
                "/actions/workflows/generate-insights.yml/runs"
                "?event=workflow_dispatch&per_page=20",
                headers=gh_headers,
            )
            if runs_resp.status_code != 200:
                return {"status": "queued", "step_label": "Waiting for GitHub Actions..."}

            runs = runs_resp.json().get("workflow_runs") or []
            if safe_request_id:
                needle = f"[{safe_request_id}]"
                latest = next(
                    (
                        r
                        for r in runs
                        if needle in str(r.get("display_title") or "")
                        or needle in str(r.get("name") or "")
                    ),
                    None,
                )
            else:
                dispatched_ts = _parse_iso_ts(dispatched_at)
                if dispatched_ts is not None:
                    matching = [
                        r
                        for r in runs
                        if (_parse_iso_ts(r.get("created_at")) or 0.0) >= dispatched_ts - 10.0
                    ]
                    latest = matching[0] if matching else None
                else:
                    latest = runs[0] if runs else None

        if latest is None:
            return {
                "status": "queued",
                "step_label": "Waiting for GitHub Actions run to start...",
            }

        matched_run_id = str(latest["id"]) if latest.get("id") is not None else None
        status = latest.get("status")

        if status == "completed":
            if latest.get("conclusion") != "success":
                return {
                    "status": "error",
                    "error": f"Workflow ended with {latest.get('conclusion')}",
                    "run_id": matched_run_id,
                }

            gen_created = _parse_iso_ts(latest.get("created_at")) or 0.0
            gen_updated = (
                _parse_iso_ts(latest.get("updated_at") or latest.get("created_at"))
                or gen_created
            )

            all_runs_resp = await client.get(
                f"https://api.github.com/repos/{cfg['gh_owner']}/{cfg['gh_repo']}"
                "/actions/runs?per_page=8",
                headers=gh_headers,
            )
            if all_runs_resp.status_code == 200:
                all_runs = all_runs_resp.json().get("workflow_runs") or []
                pages_run = next(
                    (
                        r
                        for r in all_runs
                        if r.get("name") == "pages build and deployment"
                        and (_parse_iso_ts(r.get("created_at")) or 0.0) >= gen_created
                    ),
                    None,
                )
                if pages_run and pages_run.get("status") != "completed":
                    return {
                        "status": "analyzing",
                        "step_label": "Deploying insights to GitHub Pages...",
                        "run_id": matched_run_id,
                    }
                if pages_run is None and (time.time() - gen_updated) < 20.0:
                    return {
                        "status": "analyzing",
                        "step_label": "Waiting for GitHub Pages deployment...",
                        "run_id": matched_run_id,
                    }

            gh_pages_sha = await _resolve_gh_pages_sha(client, cfg)
            bundle = await _load_view_bundle(
                client,
                cfg,
                safe_owner,
                safe_repo,
                view,
                sections=sections,
                ref=gh_pages_sha,
            )
            meta_dict = bundle.get("meta") if isinstance(bundle.get("meta"), dict) else {}
            meta_ts = _parse_iso_ts(meta_dict.get("generated_at"))
            is_fresh_for_run = meta_ts is not None and meta_ts >= gen_created - 5.0
            expected_mode = VIEW_TO_MODE[view]
            section_ready = bool(meta_dict.get("head_sha")) and (
                _meta_has_mode(meta_dict, expected_mode) or is_fresh_for_run
            )
            missing_artifact = (
                not section_ready
                or (view == "full" and (bundle.get("insights") is None or bundle.get("codemap") is None))
                or (view == "codemap" and (bundle.get("data") or {}).get("codemap") is None)
            )
            if missing_artifact and (time.time() - gen_updated) < 60.0:
                return {
                    "status": "analyzing",
                    "step_label": "Waiting for published insights on GitHub Pages...",
                    "run_id": matched_run_id,
                }
            bundle["run_id"] = matched_run_id
            return bundle

        return {
            "status": "analyzing" if status == "in_progress" else "queued",
            "step_label": (
                "Analyzing repository & generating insights..."
                if status == "in_progress"
                else "Queued in GitHub Actions..."
            ),
            "run_id": matched_run_id,
        }


@mcp.tool()
async def list_cached_repos(limit: int = 25) -> dict[str, Any]:
    """List repositories currently cached on the gh-pages branch along with their available analysis sections."""
    cfg = _load_config()
    clamped_limit = max(1, min(100, limit))
    gh_headers = _auth_headers(cfg["pat"])

    async with httpx.AsyncClient(timeout=HTTP_TIMEOUT) as client:
        gh_pages_sha = await _resolve_gh_pages_sha(client, cfg)
        tree_resp = await client.get(
            f"https://api.github.com/repos/{cfg['gh_owner']}/{cfg['gh_repo']}"
            f"/git/trees/{quote(gh_pages_sha, safe='')}?recursive=1",
            headers=gh_headers,
        )
        if tree_resp.status_code != 200:
            return {"count": 0, "repos": []}

        entries = tree_resp.json().get("tree") or []
        meta_paths = [
            str(e.get("path"))
            for e in entries
            if e.get("type") == "blob"
            and str(e.get("path", "")).startswith("insights/")
            and str(e.get("path", "")).endswith("-meta.json")
        ][:clamped_limit]

        async def _load_meta(meta_path: str) -> dict[str, Any] | None:
            parts = meta_path.split("/")
            if len(parts) != 3:
                return None
            owner = parts[1]
            repo = parts[2].removesuffix("-meta.json")
            if not SAFE_SEGMENT_RE.match(owner) or not SAFE_SEGMENT_RE.match(repo) or ".." in owner or ".." in repo:
                return None
            data = await _fetch_json(
                client, _raw_url(cfg, owner, repo, "-meta.json", ref=gh_pages_sha)
            )
            if not data:
                return None
            return {
                "owner": owner,
                "repo": repo,
                "repo_url": data.get("repo_url", f"https://github.com/{owner}/{repo}.git"),
                "head_sha": data.get("head_sha", ""),
                "generated_at": data.get("generated_at", ""),
                "ai_status": data.get("ai_status", ""),
                "sections": data.get("sections"),
            }

        results = await asyncio.gather(*(_load_meta(p) for p in meta_paths))
        repos = [r for r in results if r is not None]
        return {"count": len(repos), "repos": repos}


_allowed_origin = os.getenv("ALLOWED_ORIGIN", "*").strip() or "*"
_mcp_asgi = mcp.http_app(path="/api/mcp", stateless_http=True, json_response=True)

app = CORSMiddleware(
    _mcp_asgi,
    allow_origins=[_allowed_origin],
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Accept", "Mcp-Session-Id", "Last-Event-ID"],
)
