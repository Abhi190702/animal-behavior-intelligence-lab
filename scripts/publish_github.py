"""Publish ABIL using an existing, account-scoped Git Credential Manager login.

Credentials remain in memory and are never printed or written to project files.
"""

import argparse
import json
import os
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

OWNER = "Abhi190702"
REPO = "animal-behavior-intelligence-lab"
API = "https://api.github.com"


def credentials():
    result = subprocess.run(
        ["git", "credential", "fill"],
        input=f"protocol=https\nhost=github.com\nusername={OWNER}\n\n",
        text=True,
        capture_output=True,
        check=True,
        env=dict(os.environ, GCM_INTERACTIVE="never"),
    )
    fields = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)
    return fields["password"]


def request(token, path, method="GET", payload=None, content_type="application/json"):
    url = path if path.startswith("https://uploads.github.com/") else API + path
    data = json.dumps(payload).encode() if isinstance(payload, dict) else payload
    req = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers={
            "Authorization": "Bearer " + token,
            "Accept": "application/vnd.github+json",
            "User-Agent": "ABIL-publication",
            "Content-Type": content_type,
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as response:
            body = response.read()
            return json.loads(body) if body else {}
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return None
        raise RuntimeError(f"GitHub HTTP {error.code}: {error.read().decode()[:700]}") from None


def main(action):
    token = credentials()
    identity = request(token, "/user")
    if identity["login"].lower() != OWNER.lower():
        raise RuntimeError("Authenticated account does not match requested owner")
    base = f"/repos/{OWNER}/{REPO}"
    if action == "create":
        repo = request(token, base)
        if repo is None:
            repo = request(
                token,
                "/user/repos",
                "POST",
                {
                    "name": REPO,
                    "private": False,
                    "auto_init": False,
                    "description": "Reproducible animal movement analysis with a synthetic benchmark, research manuscript, Streamlit dashboard and CLI.",
                },
            )
        print(json.dumps({k: repo[k] for k in ["html_url", "private", "default_branch"]}))
    elif action == "status":
        repo = request(token, base)
        runs = request(token, base + "/actions/runs?per_page=10")
        pages = request(token, base + "/pages")
        print(
            json.dumps(
                {
                    "repository": repo["html_url"] if repo else None,
                    "pages": pages,
                    "runs": [
                        {
                            k: r[k]
                            for k in ["id", "name", "status", "conclusion", "html_url", "head_sha"]
                        }
                        for r in (runs or {}).get("workflow_runs", [])
                    ],
                },
                indent=2,
            )
        )
    elif action == "pages":
        result = request(token, base + "/pages")
        if result is None:
            result = request(token, base + "/pages", "POST", {"build_type": "workflow"})
        request(token, base, "PATCH", {"homepage": result.get("html_url", "")})
        request(
            token,
            base + "/actions/workflows/pages.yml/dispatches",
            "POST",
            {"ref": "codex/publication"},
        )
        print(json.dumps({"pages_url": result.get("html_url"), "dispatch": "requested"}))
    elif action == "release":
        tag = "v0.1.0"
        release = request(token, base + f"/releases/tags/{tag}")
        if release is None:
            release = request(
                token,
                base + "/releases",
                "POST",
                {
                    "tag_name": tag,
                    "target_commitish": "codex/publication",
                    "name": "ABIL 0.1.0 - synthetic reproducibility study",
                    "body": Path("research/RELEASE_NOTES.md").read_text(encoding="utf-8"),
                    "draft": False,
                    "prerelease": True,
                },
            )
        assets = [
            Path("outputs/publication-study-full/synthetic-dataset.zip"),
            Path("research/paper.pdf"),
            Path("research/publication-artifacts.zip"),
        ]
        assets.extend(sorted(Path("dist").glob("*.whl")))
        assets.extend(sorted(Path("dist").glob("*.tar.gz")))
        existing = {a["name"]: a for a in release["assets"]}
        for path in assets:
            if path.name in existing:
                if existing[path.name]["size"] != path.stat().st_size:
                    raise RuntimeError(f"Existing asset size differs: {path.name}")
                continue
            url = release["upload_url"].split("{")[0] + "?name=" + urllib.parse.quote(path.name)
            asset = request(token, url, "POST", path.read_bytes(), "application/octet-stream")
            print(json.dumps({"uploaded": asset["name"], "bytes": asset["size"]}), flush=True)
        print(json.dumps({"release_url": release["html_url"]}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["create", "status", "pages", "release"])
    main(parser.parse_args().action)
