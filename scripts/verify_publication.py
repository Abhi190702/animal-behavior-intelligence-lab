"""Audit published tables, artifacts and static-site links without network access."""

import hashlib
import json
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.targets = []

    def handle_starttag(self, tag, attrs):
        for name, value in attrs:
            if name in {"href", "src"} and value:
                self.targets.append(value)


def verify():
    research = ROOT / "research"
    summary = json.loads((research / "study_summary.json").read_text())
    assert summary["status"] == "complete" and summary["replicates"] == 100
    table = pd.read_csv(research / "replicate_results.csv")
    assert len(table) == 1800 and table.seed.nunique() == 100
    assert set(table.seed) == set(range(10000, 10100))
    assert (table.groupby("seed").size() == 18).all()
    for metric in ["coordinate_rmse_px", "path_bias_percent", "shared_bias_percent"]:
        assert np.isfinite(table[metric]).all()
    assert table.coverage_fraction.between(0, 1).all()
    assert (table.observed_usable_time_s <= table.usable_time_s + 1e-9).all()
    assert (table.shared_intersection_time_s <= table.usable_time_s + 1e-9).all()
    # The two thresholds have exactly the same accepted samples in this simulator.
    keys = ["seed", "interpolation_gap_s", "median_window_s"]
    a = table[table.confidence_threshold == 0.5].sort_values(keys)
    b = table[table.confidence_threshold == 0.8].sort_values(keys)
    metrics = [
        "coordinate_rmse_px",
        "path_bias_percent",
        "coverage_fraction",
        "shared_bias_percent",
    ]
    np.testing.assert_allclose(a[metrics], b[metrics], rtol=1e-12, atol=1e-12)
    aggregates = pd.read_csv(research / "aggregate_results.csv")
    assert len(aggregates) == 18 * 8 and (aggregates.n == 100).all()
    assert (aggregates.ci_low <= aggregates["mean"] + 1e-12).all()
    assert (aggregates["mean"] <= aggregates.ci_high + 1e-12).all()
    manifest = json.loads((research / "publication_manifest.json").read_text())
    for name, expected in manifest["files"].items():
        actual = hashlib.sha256((research / name).read_bytes()).hexdigest()
        assert actual == expected, f"Artifact checksum mismatch: {name}"
    checked_links = 0
    for page in (ROOT / "site").glob("*.html"):
        parser = Links()
        parser.feed(page.read_text(encoding="utf-8"))
        for target in parser.targets:
            url = urlsplit(target)
            if url.scheme or url.netloc or not url.path:
                continue
            path = (page.parent / unquote(url.path)).resolve()
            assert path.is_relative_to(ROOT / "site"), f"Link escapes site: {target}"
            assert path.is_file(), f"Broken site link: {target}"
            checked_links += 1
    paper = (research / "paper.md").read_text(encoding="utf-8")
    assert "{{" not in paper and "not a peer-reviewed article" in paper
    result = {
        "status": "passed",
        "replicates": 100,
        "analyses": 1800,
        "artifact_checksums": len(manifest["files"]),
        "local_site_links": checked_links,
        "checks": [
            "complete seed/configuration counts",
            "finite scientific metrics",
            "support bounds",
            "expected threshold equivalence",
            "bootstrap bounds",
            "artifact checksums",
            "local site links",
            "resolved paper values",
        ],
    }
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    verify()
