"""Real hard links: shared cache files must not inflate disk accounting."""
import importlib.util
import os
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "disk_usage", Path(__file__).parents[1] / "packaging" / "disk_usage.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
inspect_paths = module.inspect_paths


def test_external_link_prevents_reclaim_and_combined_scan_counts_once(tmp_path):
    cache = tmp_path / "cache"
    env = tmp_path / "env"
    cache.mkdir()
    env.mkdir()
    source = cache / "package.bin"
    source.write_bytes(b"payload" * 100)
    os.link(source, env / "package.bin")
    one = inspect_paths([env])
    assert one["unique_payload_bytes"] == 700
    assert one["estimated_reclaimable_payload_bytes"] == 0
    assert one["externally_linked_payload_bytes"] == 700
    both = inspect_paths([env, cache])
    assert both["logical_bytes"] == 1400
    assert both["unique_payload_bytes"] == 700
    assert both["duplicate_hardlink_bytes"] == 700
    assert both["estimated_reclaimable_payload_bytes"] == 700
    assert not both["errors"]


def test_overlapping_roots_and_identical_but_separate_files(tmp_path):
    sub = tmp_path / "child"
    sub.mkdir()
    (sub / "a").write_bytes(b"same")
    (sub / "b").write_bytes(b"same")
    report = inspect_paths([tmp_path, sub, sub / "a"])
    assert report["file_paths"] == report["unique_files"] == 2
    assert report["unique_payload_bytes"] == report["logical_bytes"] == 8
    assert report["estimated_reclaimable_payload_bytes"] == 8


def test_missing_path_reported_instead_of_claiming_complete_scan(tmp_path):
    report = inspect_paths([tmp_path / "missing"])
    assert len(report["errors"]) == 1
    assert report["file_paths"] == 0
