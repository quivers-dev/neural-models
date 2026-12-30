"""Check the workspace's source inventory and documentation layout."""

from datetime import date
from hashlib import sha256
from pathlib import Path
import re
import tomllib
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_SECTIONS = (
    "Getting started",
    "Packages",
    "Examples",
    "Development",
    "Releases",
    "License",
)
PACKAGE_SECTIONS = (
    "Getting started",
    "Interface",
    "Examples",
    "Checks",
    "Versions",
    "License",
)
IGNORED = {
    ".git",
    ".qvr",
    ".venv",
    ".pytest_cache",
    ".ruff_cache",
    "__pycache__",
    "build",
    "dist",
}
IDENTIFIER = re.compile(r"[a-z_][a-z0-9_]*")
FENCE = re.compile(r"(?ms)^ {0,3}(```+|~~~+)[^\n]*\n.*?^ {0,3}\1[~`]* *$")
INLINE_CODE = re.compile(r"`+[^`\n]+`+")
LINK = re.compile(r"\]\(<?([^\s)>]+)>?(?:\s+\"[^\"]*\")?\)")


def toml(path):
    with path.open("rb") as stream:
        return tomllib.load(stream)


def visible(paths):
    return {
        path for path in paths if not IGNORED.intersection(path.relative_to(ROOT).parts)
    }


def project_dirs(parent):
    assert parent.is_dir(), f"Missing {parent.relative_to(ROOT)}/"
    return {path for path in visible(parent.iterdir()) if path.is_dir()}


def workspace_members():
    entries = toml(ROOT / "qvr-workspace.toml")["workspace"]["members"]
    assert entries and len(entries) == len(set(entries)), (
        "List nonempty, unique workspace members"
    )
    members = [ROOT / entry for entry in entries]
    pending = {
        p.name: set(toml(p / "qvr.toml").get("dependencies", {})) for p in members
    }
    for member in members:
        ready = [
            name for name, deps in pending.items() if not deps.intersection(pending)
        ]
        assert ready and member.name == min(ready), (member.name, ready)
        del pending[member.name]
    return members


def project_pages(project, *, library):
    manifest = toml(project / "qvr.toml")["package"]
    name = manifest["name"]
    assert name == project.name and IDENTIFIER.fullmatch(name), project
    assert manifest["source"] == "src", project
    modules = manifest["modules"]
    assert modules and modules[0] == name and len(modules) == len(set(modules)), project
    for module in modules:
        assert module.split(".")[0] == name and all(
            map(IDENTIFIER.fullmatch, module.split("."))
        ), module
    source = project / "src"
    public = {source / (module.replace(".", "/") + ".qvr.md") for module in modules}
    examples = set()
    if library:
        for field in ("version", "description", "quivers"):
            assert manifest[field], f"Missing package.{field} in {project.name}"
        stems = manifest["examples"]
        assert stems and len(stems) == len(set(stems)), project
        assert all(map(IDENTIFIER.fullmatch, stems)), project
        examples = {source / name / "examples" / f"{stem}.qvr.md" for stem in stems}
    actual = visible(source.rglob("*.qvr.md"))
    assert actual == public | examples, (
        project.name,
        "missing",
        (public | examples) - actual,
        "undeclared",
        actual - (public | examples),
    )
    assert not visible(project.rglob("*.qvr")), f"Plain QVR sources in {project.name}"
    return public, examples


def prose(page):
    return FENCE.sub("", page.read_text(encoding="utf-8"))


def local_links(page):
    for target in LINK.findall(INLINE_CODE.sub("", prose(page))):
        url = urlsplit(target)
        if url.scheme or url.netloc or not url.path:
            continue
        yield page.parent / unquote(url.path)


def readme_links(page, sections, required):
    required = required | {page.parent / "LICENSE", page.parent / "CHANGELOG.md"}
    headings = re.findall(r"(?m)^## (.+?)\s*$", prose(page))
    assert tuple(headings) == sections, (
        f"{page.relative_to(ROOT)} headings: {headings!r}"
    )
    license_text = prose(page).split("## License")[-1]
    assert "MIT" in license_text and "Aaron Steven White" in license_text, page
    targets = {path.resolve() for path in local_links(page)}
    assert required <= targets, (
        f"{page.relative_to(ROOT)} missing links to {required - targets}"
    )


def test_workspace_and_documentation():
    for file in (".gitignore", ".github/workflows/check.yml"):
        assert (ROOT / file).is_file(), f"Missing {file}"
    assert not (ROOT / "qvr.toml").exists(), "A workspace uses qvr-workspace.toml"
    members = workspace_members()
    assert set(members) == project_dirs(ROOT / "packages"), (
        "Workspace members must match packages/"
    )
    clients = project_dirs(ROOT / "examples")
    assert clients, "Include at least one external client under examples/"

    workspace_readme = ROOT / "README.md"
    package_readmes = {member / "README.md" for member in members}
    published_pages = {workspace_readme, *package_readmes}
    approved_markdown = published_pages | {
        project / "CHANGELOG.md" for project in (ROOT, *members)
    }
    for member in members:
        public, examples = project_pages(member, library=True)
        readme_links(member / "README.md", PACKAGE_SECTIONS, public | examples)
        published_pages.update(public | examples)
        approved_markdown.update(public | examples)
    client_entries = set()
    for client in clients:
        public, _ = project_pages(client, library=False)
        client_entries.add(client / "src" / f"{client.name}.qvr.md")
        approved_markdown.update(public)
    readme_links(workspace_readme, WORKSPACE_SECTIONS, package_readmes | client_entries)

    stray = visible(ROOT.rglob("*.md")) - approved_markdown
    assert not stray, (
        f"Use canonical READMEs, changelogs or literate modules for documentation: {stray}"
    )
    for page in approved_markdown:
        for path in local_links(page):
            target = path.resolve()
            assert target.is_relative_to(ROOT) and target.is_file(), (
                f"{page}: invalid link {path}"
            )
            if page.is_relative_to(ROOT / "packages"):
                member = (
                    ROOT / "packages" / page.relative_to(ROOT / "packages").parts[0]
                )
                assert target.is_relative_to(member) or target in published_pages, (
                    f"{page}: link to an unpublished workspace page {path}"
                )


CATEGORIES = ("Added", "Changed", "Deprecated", "Removed", "Fixed", "Security")


SEMVER = r"(\d+)\.(\d+)\.(\d+)"


def check_changelog(page, version=None):
    """Check Keep a Changelog 1.1.0 headings.

    A workspace changelog (``version`` is None) opens with ``[Unreleased]``. A member
    changelog opens with ``[X.Y.Z] - Unreleased`` for its untagged manifest version, or
    with ``[Unreleased]`` once that version has a dated release. Releases follow as
    ``[X.Y.Z] - YYYY-MM-DD``, newest first, and an optional ``Lineage`` section comes last.
    """
    text = prose(page).strip()
    assert text.startswith("# Changelog\n"), page
    sections = re.split(r"(?m)^## (.+)$", text)
    headings = sections[1::2]
    assert headings, page
    released = {
        h.split("]")[0][1:]
        for h in headings
        if re.fullmatch(rf"\[{SEMVER}\] - \d{{4}}-\d\d-\d\d", h)
    }
    if version is None or version in released:
        assert headings[0] == "[Unreleased]", (page, headings[0])
    else:
        assert re.fullmatch(SEMVER, version), (page, version)
        assert headings[0] == f"[{version}] - Unreleased", (page, headings[0])
    previous_date, previous_version = date.max, None
    for i in range(1, len(sections), 2):
        heading, body = sections[i : i + 2]
        if heading == "Lineage":
            assert i == len(sections) - 2 and body.strip(), page
            assert not re.search(r"(?m)^### ", body), page
            continue
        if i > 1:
            release = re.fullmatch(rf"\[{SEMVER}\] - (\d{{4}}-\d\d-\d\d)", heading)
            assert release, (page, heading)
            number = tuple(map(int, release.groups()[:3]))
            released_on = date.fromisoformat(release[4])
            assert released_on <= previous_date, page
            assert previous_version is None or number < previous_version, page
            previous_date, previous_version = released_on, number
        categories = re.findall(r"(?m)^### (.+)$", body)
        assert categories == [c for c in CATEGORIES if c in categories], page
        opening = i == 1 and heading.rstrip("]").endswith("Unreleased")
        assert categories or (opening and not body.strip()), page


def test_changelogs_and_licenses():
    template = (ROOT / "LICENSE").read_text().strip()
    title, _, terms = template.split("\n\n", 2)
    assert title == "MIT License"
    # Check the MIT terms independently of line wrapping and the notice year.
    assert (
        sha256(" ".join(terms.split()).encode()).hexdigest()
        == "fe2a9817987f862eaced948f0468c7f51d2fedfc48c5c505b246a49a3870e9a5"
    )
    check_changelog(ROOT / "CHANGELOG.md")
    for project in workspace_members():
        version = toml(project / "qvr.toml")["package"]["version"]
        check_changelog(project / "CHANGELOG.md", version)
    for project in (ROOT, *workspace_members()):
        license_path = project / "LICENSE"
        heading, notice, body = license_path.read_text().strip().split("\n\n", 2)
        assert heading == title and body.split() == terms.split(), license_path
        assert re.fullmatch(
            r"Copyright \(c\) \d{4}(?:-\d{4})? Aaron Steven White", notice
        ), license_path


def test_changelog_lineage_follows_releases(tmp_path):
    import pytest

    page = tmp_path / "CHANGELOG.md"
    start = "# Changelog\n\nThe format follows Keep a Changelog.\n\n## [Unreleased]\n"
    release = "\n## [0.1.0] - 2026-01-01\n\n### Added\n\n- A reader.\n"
    older = "\n## [0.0.9] - 2025-12-01\n\n### Added\n\n- A map.\n"
    lineage = "\n## Lineage\n\n- 2026-01-01. Local move of a fixture.\n"
    page.write_text(start + release + older + lineage)
    check_changelog(page)
    check_changelog(page, "0.1.0")
    pending = "# Changelog\n\n## [0.2.0] - Unreleased\n\n### Added\n\n- A view.\n"
    page.write_text(pending + release)
    check_changelog(page, "0.2.0")
    for invalid in (lineage + release, release + lineage + lineage, "## Lineage\n"):
        page.write_text(start + invalid)
        with pytest.raises(AssertionError):
            check_changelog(page)
    wrong = (
        ("# Changelog\n\n## Unreleased\n", None),
        ("# Changelog\n\n## [0.1.0] - Unreleased\n", None),
        ("# Changelog\n\n## [Unreleased]\n", "0.2.0"),
        ("# Changelog\n\n## [0.1.0] - Unreleased\n", "0.2.0"),
        (start + "\n## 0.1.0 - 2026-01-01\n\n### Added\n\n- A reader.\n", None),
        (start + older + release, None),
        (start + "\n## [0.1.0] - 2026-01-01\n\n### Fixed\n\n- x.\n\n### Added\n\n- y.\n", None),
    )
    for text, version in wrong:
        page.write_text(text)
        with pytest.raises(AssertionError):
            check_changelog(page, version)
