#!/usr/bin/env python3
"""
GitLab Bulk Extractor - Fetches code from all 5.6M+ public GitLab repos.
Uses GitLab API v4 with pagination and parallel workers.
"""
import os
import json
import hashlib
import time
import argparse
import requests
from pathlib import Path
from typing import Iterator, Dict, List
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

GITLAB_API = "https://gitlab.com/api/v4"
RAW_EXTENSIONS = {
    ".py", ".js", ".ts", ".jsx", ".tsx", ".java", ".c", ".cpp", ".h", ".hpp",
    ".cs", ".go", ".rs", ".rb", ".php", ".swift", ".kt", ".scala", ".r",
    ".m", ".mm", ".pl", ".sh", ".bash", ".zsh", ".fish", ".ps1", ".bat",
    ".sql", ".html", ".css", ".scss", ".less", ".vue", ".svelte",
    ".yaml", ".yml", ".toml", ".json", ".xml", ".ini", ".cfg",
    ".md", ".rst", ".txt", ".tex", ".latex",
    ".dockerfile", ".makefile", ".cmake", ".gradle", ".sbt",
    ".ex", ".exs", ".erl", ".hs", ".ml", ".clj", ".lua", ".dart",
    ".zig", ".nim", ".v", ".jl", ".elm", ".tf", ".hcl",
}

class GitLabExtractor:
    """Extract code from public GitLab repositories."""

    def __init__(
        self,
        output_dir: str = "data/raw",
        token: str = None,
        max_repos: int = None,
        max_files_per_repo: int = 100,
        workers: int = 8,
    ):
        self.output_dir = Path(output_dir) / "gitlab"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.token = token or os.getenv("GITLAB_TOKEN")
        self.max_repos = max_repos
        self.max_files_per_repo = max_files_per_repo
        self.workers = workers
        self.seen_hashes = set()
        self.lock = threading.Lock()
        self.stats = {"repos": 0, "files": 0, "kept": 0, "dupes": 0}

    def _headers(self) -> Dict:
        headers = {"Accept": "application/json"}
        if self.token:
            headers["PRIVATE-TOKEN"] = self.token
        return headers

    def _paginated_get(self, url: str, params: Dict = None) -> Iterator[Dict]:
        """Paginated GET request."""
        if params is None:
            params = {}
        params["per_page"] = 100
        page = 1

        while True:
            params["page"] = page
            try:
                resp = requests.get(url, headers=self._headers(), params=params, timeout=30)
                resp.raise_for_status()
                data = resp.json()
                if not data:
                    break
                for item in data:
                    yield item
                page += 1
                # Rate limit: 20 requests/minute for unauthenticated
                time.sleep(3 if not self.token else 0.5)
            except requests.exceptions.RequestException as e:
                print(f"  API error on page {page}: {e}")
                break

    def list_public_projects(self) -> Iterator[Dict]:
        """List all public projects on GitLab.com."""
        url = f"{GITLAB_API}/projects"
        params = {"visibility": "public", "order_by": "last_activity_at", "sort": "desc"}
        yield from self._paginated_get(url, params)

    def get_project_files(self, project_id: int, path: str = "") -> List[Dict]:
        """Get file tree for a project."""
        url = f"{GITLAB_API}/projects/{project_id}/repository/tree"
        params = {"path": path, "recursive": "true", "per_page": 100}
        files = []
        try:
            resp = requests.get(url, headers=self._headers(), params=params, timeout=30)
            resp.raise_for_status()
            for item in resp.json():
                if item.get("type") == "blob":
                    files.append(item)
        except Exception:
            pass
        return files

    def get_file_content(self, project_id: int, file_path: str) -> str:
        """Get raw file content."""
        url = f"{GITLAB_API}/projects/{project_id}/repository/files/{file_path}/raw"
        try:
            resp = requests.get(url, headers=self._headers(), timeout=30)
            resp.raise_for_status()
            return resp.text
        except Exception:
            return ""

    def _is_code_file(self, path: str) -> bool:
        """Check if file is code based on extension."""
        for ext in RAW_EXTENSIONS:
            if path.lower().endswith(ext):
                return True
        return False

    def _hash_text(self, text: str) -> str:
        return hashlib.md5(text.encode()).hexdigest()

    def extract_project(self, project: Dict) -> int:
        """Extract code from a single project."""
        project_id = project["id"]
        project_name = project.get("path_with_namespace", str(project_id))

        files = self.get_project_files(project_id)
        code_files = [f for f in files if self._is_code_file(f.get("path", ""))]

        if not code_files:
            return 0

        output_file = self.output_dir / f"{project_name.replace('/', '_')}.jsonl"
        kept = 0

        with open(output_file, "w") as f:
            for file_info in code_files[:self.max_files_per_repo]:
                file_path = file_info["path"]
                content = self.get_file_content(project_id, file_path)
                if not content or len(content) < 50:
                    continue

                with self.lock:
                    h = self._hash_text(content)
                    if h in self.seen_hashes:
                        self.stats["dupes"] += 1
                        continue
                    self.seen_hashes.add(h)

                record = {
                    "text": content,
                    "source": "gitlab",
                    "repo": project_name,
                    "path": file_path,
                    "language": file_path.split(".")[-1] if "." in file_path else "unknown",
                }
                f.write(json.dumps(record) + "\n")
                kept += 1
                self.stats["kept"] += 1

        return kept

    def extract_all(self) -> int:
        """Extract from all public GitLab repos."""
        print(f"Extracting from GitLab public repos (max: {self.max_repos or 'all'})...")
        total = 0

        for project in self.list_public_projects():
            if self.max_repos and self.stats["repos"] >= self.max_repos:
                break

            count = self.extract_project(project)
            self.stats["repos"] += 1
            total += count

            if self.stats["repos"] % 100 == 0:
                print(f"  Repos: {self.stats['repos']:,} | Files: {self.stats['kept']:,} | Dupes: {self.stats['dupes']:,}")

        print(f"\nDone: {self.stats['repos']:,} repos | {self.stats['kept']:,} files | {self.stats['dupes']:,} dupes")
        return total

    def extract_top_starred(self, min_stars: int = 100, max_repos: int = 5000) -> int:
        """Extract from top starred repos only (faster, higher quality)."""
        print(f"Extracting top GitLab repos (>{min_stars} stars, max: {max_repos})...")
        total = 0
        count = 0

        for project in self.list_public_projects():
            if count >= max_repos:
                break
            if project.get("star_count", 0) < min_stars:
                continue

            kept = self.extract_project(project)
            count += 1
            total += kept

            if count % 100 == 0:
                print(f"  Repos: {count:,} | Files: {total:,}")

        print(f"\nDone: {count:,} repos | {total:,} files")
        return total


def main():
    parser = argparse.ArgumentParser(description="Extract code from GitLab public repos")
    parser.add_argument("--output", default="data/raw", help="Output directory")
    parser.add_argument("--token", default=None, help="GitLab personal access token")
    parser.add_argument("--max-repos", type=int, default=None, help="Max repos to process")
    parser.add_argument("--max-files", type=int, default=100, help="Max files per repo")
    parser.add_argument("--mode", choices=["all", "top-starred"], default="top-starred")
    parser.add_argument("--min-stars", type=int, default=100, help="Min stars for top-starred mode")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    extractor = GitLabExtractor(
        output_dir=args.output,
        token=args.token,
        max_repos=args.max_repos,
        max_files_per_repo=args.max_files,
        workers=args.workers,
    )

    if args.mode == "top-starred":
        extractor.extract_top_starred(args.min_stars)
    else:
        extractor.extract_all()


if __name__ == "__main__":
    main()