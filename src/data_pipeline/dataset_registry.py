"""
BashCoder Dataset Registry - 60+ TB of code across GitHub, GitLab, HuggingFace
Auto-generated from research. DO NOT EDIT MANUALLY.
"""

DATASET_REGISTRY = {
    # ============================================================
    # TIER 1: MASSIVE (10TB+) - Primary training sources
    # ============================================================
    "the-stack-v2": {
        "name": "The Stack v2",
        "source": "huggingface",
        "url": "https://huggingface.co/datasets/bigcode/the-stack-v2",
        "size_tb": 67.5,
        "deduped_tb": 32.1,
        "tokens_b": 900,
        "files_b": 3.28,
        "languages": 658,
        "license": "CC BY-SA 4.0",
        "hf_repo": "bigcode/the-stack-v2",
        "split": "train",
        "streaming": True,
        "fields": ["text", "repo_name", "path", "language", "license", "size"],
        "priority": 1,
        "token_budget_gb": 100,  # Download up to 100GB
    },
    "the-stack-v2-dedup": {
        "name": "The Stack v2 Deduplicated",
        "source": "huggingface",
        "url": "https://huggingface.co/datasets/bigcode/the-stack-v2-dedup",
        "size_tb": 32.1,
        "tokens_b": 900,
        "hf_repo": "bigcode/the-stack-v2-dedup",
        "split": "train",
        "streaming": True,
        "fields": ["text", "repo_name", "path", "language", "license", "size"],
        "priority": 1,
        "token_budget_gb": 50,
    },
    "code-clippy-github": {
        "name": "Code Clippy GitHub",
        "source": "huggingface",
        "url": "https://huggingface.co/datasets/CodedotAI/code_clippy_github",
        "size_tb": 16.0,
        "hf_repo": "CodedotAI/code_clippy_github",
        "streaming": True,
        "fields": ["code", "repo_name", "path", "language"],
        "priority": 1,
        "token_budget_gb": 50,
    },

    # ============================================================
    # TIER 2: LARGE (1-10TB) - Secondary training sources
    # ============================================================
    "the-stack-v1": {
        "name": "The Stack v1",
        "source": "huggingface",
        "url": "https://huggingface.co/datasets/bigcode/the-stack",
        "size_tb": 6.4,
        "deduped_tb": 2.9,
        "tokens_b": 200,
        "hf_repo": "bigcode/the-stack",
        "split": "train",
        "streaming": True,
        "fields": ["content", "repo_name", "path", "language", "license"],
        "priority": 2,
        "token_budget_gb": 30,
    },
    "github-code": {
        "name": "GitHub Code (CodeParrot)",
        "source": "huggingface",
        "url": "https://huggingface.co/datasets/codeparrot/github-code",
        "size_tb": 1.0,
        "files_m": 115,
        "hf_repo": "codeparrot/github-code",
        "split": "train",
        "streaming": True,
        "fields": ["code", "repo_name", "path", "language", "license", "size"],
        "priority": 2,
        "token_budget_gb": 30,
    },
    "public-git-archive": {
        "name": "Public Git Archive (PGA)",
        "source": "http",
        "url": "https://www.github.com/src-d/datasets",
        "size_tb": 3.0,
        "repos_k": 182,
        "tool": "pga",
        "format": "siva",
        "priority": 2,
        "token_budget_gb": 20,
    },

    # ============================================================
    # TIER 3: MEDIUM (100GB-1TB) - Curated training sources
    # ============================================================
    "starcoderdata": {
        "name": "StarCoder Data",
        "source": "huggingface",
        "url": "https://huggingface.co/datasets/bigcode/starcoderdata",
        "size_gb": 783,
        "tokens_b": 250,
        "hf_repo": "bigcode/starcoderdata",
        "split": "train",
        "streaming": True,
        "fields": ["content", "repo_name", "path", "language"],
        "languages": 86,
        "license": "Apache 2.0",
        "priority": 2,
        "token_budget_gb": 20,
    },
    "starcoder2-extras": {
        "name": "StarCoder2 Extras",
        "source": "huggingface",
        "url": "https://huggingface.co/datasets/bigcode/starcoder2data-extras",
        "size_gb": 151,
        "hf_repo": "bigcode/starcoder2data-extras",
        "split": "train",
        "streaming": True,
        "priority": 3,
        "token_budget_gb": 10,
    },
    "common-pile-stackv2": {
        "name": "Common Pile Stack v2",
        "source": "huggingface",
        "url": "https://huggingface.co/datasets/common-pile/stackv2",
        "size_gb": 1280,
        "hf_repo": "common-pile/stackv2",
        "split": "train",
        "streaming": True,
        "priority": 2,
        "token_budget_gb": 15,
    },
    "nemotron-code-v3": {
        "name": "NVIDIA Nemotron Code v3",
        "source": "huggingface",
        "url": "https://huggingface.co/datasets/Johnblick187/Nemotron-Pretraining-Code-v3",
        "tokens_b": 173,
        "hf_repo": "Johnblick187/Nemotron-Pretraining-Code-v3",
        "split": "train",
        "streaming": True,
        "priority": 3,
        "token_budget_gb": 10,
    },
    "slimpajama-627b": {
        "name": "SlimPajama 627B",
        "source": "huggingface",
        "url": "https://huggingface.co/datasets/cerebras/SlimPajama-627B",
        "tokens_b": 627,
        "hf_repo": "cerebras/SlimPajama-627B",
        "split": "train",
        "streaming": True,
        "priority": 3,
        "token_budget_gb": 10,
    },
    "redpajama-1t": {
        "name": "RedPajama v1",
        "source": "huggingface",
        "url": "https://huggingface.co/datasets/togethercomputer/RedPajama-Data",
        "tokens_b": 1200,
        "code_tokens_b": 98,
        "hf_repo": "togethercomputer/RedPajama-Data",
        "split": "train",
        "streaming": True,
        "priority": 3,
        "token_budget_gb": 10,
    },

    # ============================================================
    # TIER 4: SPECIALIZED - Benchmark/quality datasets
    # ============================================================
    "codeparrot-clean": {
        "name": "CodeParrot Clean",
        "source": "huggingface",
        "url": "https://huggingface.co/datasets/codeparrot/codeparrot-clean",
        "size_gb": 50,
        "hf_repo": "codeparrot/codeparrot-clean",
        "split": "train",
        "streaming": True,
        "fields": ["text"],
        "priority": 4,
        "token_budget_gb": 5,
    },
    "codesearchnet": {
        "name": "CodeSearchNet",
        "source": "huggingface",
        "url": "https://huggingface.co/datasets/code-search-net/code_search_net",
        "size_mb": 2000,
        "pairs_m": 2.07,
        "hf_repo": "code-search-net/code_search_net",
        "languages": ["go", "java", "javascript", "php", "python", "ruby"],
        "priority": 4,
        "token_budget_gb": 1,
    },
    "humaneval": {
        "name": "HumanEval",
        "source": "huggingface",
        "url": "https://huggingface.co/datasets/openai_humaneval",
        "hf_repo": "openai_humaneval",
        "split": "test",
        "priority": 5,  # Eval only
        "token_budget_gb": 0,
    },
    "mbpp": {
        "name": "MBPP",
        "source": "huggingface",
        "url": "https://huggingface.co/datasets/mbpp",
        "hf_repo": "mbpp",
        "split": "test",
        "priority": 5,  # Eval only
        "token_budget_gb": 0,
    },

    # ============================================================
    # GITLAB SOURCES
    # ============================================================
    "software-heritage-graph": {
        "name": "Software Heritage Graph",
        "source": "aws-s3",
        "url": "https://datasets.softwareheritage.org/",
        "aws_bucket": "softwareheritage",
        "nodes_b": 53.5,
        "edges_t": 1.0,
        "includes_gitlab": True,
        "format": "orc",
        "priority": 2,
        "token_budget_gb": 0,  # Metadata only
    },
    "gitlab-public-5.6m": {
        "name": "GitLab.com Public Repos",
        "source": "gitlab-api",
        "url": "https://gitlab.com/api/v4/projects",
        "repos_m": 5.6,
        "includes_gitlab": True,
        "priority": 2,
        "token_budget_gb": 30,
    },

    # ============================================================
    # BIGQUERY SOURCES
    # ============================================================
    "bigquery-github": {
        "name": "GitHub on BigQuery",
        "source": "bigquery",
        "url": "https://console.cloud.google.com/bigquery?p=bigquery-public-data&d=github_repos",
        "size_tb": 3.0,
        "free_tb_month": 1,
        "priority": 2,
        "token_budget_gb": 10,
    },
    "gharchive": {
        "name": "GH Archive",
        "source": "bigquery",
        "url": "https://www.gharchive.org/",
        "size_tb": 5.0,
        "free_tb_month": 1,
        "priority": 3,
        "token_budget_gb": 5,
    },
}

# Total token budget across all sources
TOTAL_TOKEN_BUDGET_GB = sum(
    ds.get("token_budget_gb", 0) for ds in DATASET_REGISTRY.values()
)

# Sources by priority
PRIORITY_1 = {k: v for k, v in DATASET_REGISTRY.items() if v.get("priority", 99) == 1}
PRIORITY_2 = {k: v for k, v in DATASET_REGISTRY.items() if v.get("priority", 99) == 2}
PRIORITY_3 = {k: v for k, v in DATASET_REGISTRY.items() if v.get("priority", 99) == 3}

# Sources by access method
HUGGINGFACE_SOURCES = {k: v for k, v in DATASET_REGISTRY.items() if v.get("source") == "huggingface"}
BIGQUERY_SOURCES = {k: v for k, v in DATASET_REGISTRY.items() if v.get("source") == "bigquery"}
AWS_SOURCES = {k: v for k, v in DATASET_REGISTRY.items() if v.get("source") == "aws-s3"}
GITLAB_SOURCES = {k: v for k, v in DATASET_REGISTRY.items() if v.get("includes_gitlab")}

def print_registry_summary():
    print("=" * 70)
    print("BASHCODER DATASET REGISTRY")
    print("=" * 70)
    print(f"Total datasets: {len(DATASET_REGISTRY)}")
    print(f"Total token budget: {TOTAL_TOKEN_BUDGET_GB} GB")
    print()
    
    for priority, name in [(1, "TIER 1 (MASSIVE 10TB+)"), (2, "TIER 2 (LARGE 1-10TB)"), (3, "TIER 3 (MEDIUM 100GB-1TB)"), (4, "TIER 4 (SPECIALIZED)")]:
        sources = {k: v for k, v in DATASET_REGISTRY.items() if v.get("priority") == priority}
        if sources:
            total_tb = sum(v.get("size_tb", v.get("size_gb", 0) / 1000) for v in sources.values())
            print(f"{name}:")
            print(f"  Datasets: {len(sources)}")
            print(f"  Total size: ~{total_tb:.1f} TB")
            for k, v in sources.items():
                size = v.get("size_tb", v.get("size_gb", v.get("size_mb", 0) / 1000))
                print(f"    - {v['name']}: {size} TB | {v.get('languages', 'multi')} langs")
            print()

if __name__ == "__main__":
    print_registry_summary()