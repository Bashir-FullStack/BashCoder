from setuptools import setup, find_packages

setup(
    name="bashcoder",
    version="0.1.0",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    entry_points={
        "console_scripts": [
            "bashcoder-download=scripts.download_datasets:main",
            "bashcoder-dedup=scripts.deduplicate:main",
            "bashcoder-tokenize=scripts.tokenize:main",
            "bashcoder-train=scripts.train:main",
            "bashcoder-serve=api.server:app",
        ],
    },
)