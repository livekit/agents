"""Run from the root with uv run python docs/internals/telemetry-audit/inventory.py.

Scan production Python calls and Rust log macros and ABI declarations. Compare pinned
main, the v2.0 base from PR #9196 and the working tree. This is a source inventory, not wire evidence.
"""

import ast
import csv
import io
import json
import re
import subprocess
import tarfile
from collections import defaultdict
from difflib import SequenceMatcher
from itertools import zip_longest
from pathlib import Path

OUT = Path(__file__).parent
ROOTS = ["livekit-agents", "livekit-plugins", "python", "rust/crates"]
REFS = {
    "main": "33a111b14faa3579d92c0148b2edde42ad8abc76",
    "v2": "3036e2afacae512032a9541123b7e997a2f26517",
    "port": None,
}


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", *args])


def production(path: str) -> bool:
    p = Path(path)
    return (
        p.suffix in {".rs", ".py"}
        and not any(
            x in p.parts
            for x in (
                "tests",
                "test",
                "benches",
                "examples",
                "scripts",
                "fixtures",
                "lk-agents-fuzz",
                "_generated",
            )
        )
        and "_test_" not in p.stem
        and not p.stem.startswith("test_")
        and not p.stem.endswith("_tests")
        and ("livekit/" in path or "/src/" in path)
    )


def sources(ref: str | None) -> dict[str, str]:
    if not ref:
        return {
            p: Path(p).read_text()
            for p in git("ls-files", "--cached", "--others", "--exclude-standard", "--", *ROOTS)
            .decode()
            .splitlines()
            if production(p) and Path(p).exists()
        }
    roots = ROOTS[:2] if ref == REFS["main"] else ROOTS[2:]
    with tarfile.open(fileobj=io.BytesIO(git("archive", ref, *roots))) as archive:
        return {
            m.name: archive.extractfile(m).read().decode()
            for m in archive
            if m.isfile() and production(m.name)
        }


def scan(files: dict[str, str]):
    constants = {}
    for path, s in files.items():
        if (
            "lk-agents-voice/src/" in path
            or "telemetry" in path
            or path.endswith(("types.rs", "types.py", "attributes.rs"))
        ):
            constants.update(
                re.findall(
                    r'(?m)^\s*(?:(?:pub )?const )?([A-Z][A-Z_0-9]+)(?:: [^=\n]+)?\s*=\s*"([^"]+)"',
                    s,
                )
            )

    def resolve(x):
        if x.startswith('"'):
            return x.strip('"')
        return constants.get(re.split(r"::|\.", x)[-1], "<" + x + ">")

    def value(x):
        if isinstance(x, ast.Constant) and isinstance(x.value, str):
            return x.value
        if isinstance(x, ast.JoinedStr):
            return "".join(t.value if isinstance(t, ast.Constant) else "{}" for t in x.values)
        return resolve(ast.unparse(x))

    for path, s in files.items():
        if path.endswith(".py"):
            tree = ast.parse(s)
            for n in ast.walk(tree):
                if (
                    isinstance(n, ast.Attribute)
                    and n.attr.startswith("ATTR_")
                    and n.attr in constants
                ):
                    yield "attribute", constants[n.attr], path, n.lineno, "reference", []
                if (
                    isinstance(n, ast.Call)
                    and isinstance(n.func, ast.Attribute)
                    and n.func.attr in {"setdefault", "update"}
                    and path.endswith(("/cli.py", "/job.py"))
                    and ast.unparse(n.func.value).endswith("fields")
                    and n.args
                    and isinstance(n.args[0], ast.Constant)
                ):
                    yield "log field", value(n.args[0]), path, n.lineno, "formatter", []
                if not isinstance(n, ast.Call):
                    continue
                method = ast.unparse(n.func)
                op = method.split(".")[-1]
                kw = {x.arg: x.value for x in n.keywords}

                def arg(i, key, n=n, kw=kw):
                    return n.args[i] if len(n.args) > i else kw.get(key)

                if (
                    op
                    in {
                        "error",
                        "warning",
                        "warn",
                        "exception",
                        "debug",
                        "trace",
                        "info",
                        "critical",
                        "log",
                        "dev",
                        "fatal",
                    }
                    and "log" in method.lower().rsplit(".", 1)[0]
                ):
                    msg = arg(int(op == "log"), "msg")
                    if msg is None:
                        continue
                    level = (
                        ast.unparse(n.args[0])
                        if op == "log" and n.args
                        else {"exception": "error", "warn": "warning"}.get(op, op)
                    )
                    extra = kw.get("extra")
                    fields = (
                        [value(x) for x in extra.keys if x]
                        if isinstance(extra, ast.Dict)
                        else (["<dynamic>"] if extra else [])
                    )
                    if op == "exception" or "exc_info" in kw:
                        fields.append("exception.stacktrace")
                    yield "log", value(msg), path, n.lineno, level, fields
                if op in {
                    "start_span",
                    "start_as_current_span",
                    "add_event",
                    "set_attribute",
                    "set_attributes",
                    "record_exception",
                }:
                    item = arg(0, "name" if op != "set_attribute" else "key")
                    if op == "record_exception":
                        yield "event", "exception", path, n.lineno, "", []
                    if item and op not in {"set_attributes", "record_exception"}:
                        kind = {"add_event": "event", "set_attribute": "attribute"}.get(op, "span")
                        yield kind, value(item), path, n.lineno, "", []
                    attrs = item if op == "set_attributes" else kw.get("attributes")
                    if isinstance(attrs, ast.Dict):
                        for x in attrs.keys:
                            if x:
                                yield "attribute", value(x), path, x.lineno, "", []
            for m in re.finditer(r'(?m)^\s*(?:self\.)?_\w+_span_name[^=\n]*=\s*"([^"]+)"', s):
                yield "span", m[1], path, s.count("\n", 0, m.start()) + 1, "declared", []
            if path.endswith("telemetry/traces.py"):
                for m in re.finditer(r'_get_logger\("([^"]+)"\)', s):
                    yield "record", m[1], path, s.count("\n", 0, m.start()) + 1, "declared", []
                for m in re.finditer(r'body="([^"]+)"', s):
                    yield "record body", m[1], path, s.count("\n", 0, m.start()) + 1, "declared", []
            if path.endswith("trace_types.py"):
                for m in re.finditer(r'(?m)^ATTR_\w+\s*=\s*"([^"]+)"', s):
                    yield "attribute", m[1], path, s.count("\n", 0, m.start()) + 1, "declared", []
            continue

        def line(m, s=s):
            return s.count("\n", 0, m.start()) + 1

        for m in re.finditer(
            r'DiagnosticEvent::(warning|error|info)\(\s*("(?:[^"\\]|\\.)*"|[\w:]+)\s*,?\s*\)', s
        ):
            chain = s[m.end() :].split(";", 1)[0][:500]
            fields = re.findall(r'\.with\(\s*"([^"]+)"', chain)
            yield "log", resolve(m[2]), path, line(m), m[1], fields
        for m in re.finditer(
            r'pub const ([A-Z][A-Z_0-9]+): &str = "(lk\.(?:pii|retry|agentdb)\.[^"]+)"', s
        ):
            if path.endswith("telemetry/spans/common.rs"):
                yield "log field", m[2], path, line(m), "declared", []
        for m in re.finditer(r'#\[record\(scope = "[^"]+", body = "([^"]+)"', s):
            yield "record body", m[1], path, line(m), "declared", []
        for m in re.finditer(r'#\[(span|event|record)\(\s*(?:name|scope)\s*=\s*"([^"]+)"', s):
            yield m[1], m[2], path, line(m), "declared", []
        for m in re.finditer(r'Key::Owned\(format!\("(lk\.[\w.]+\.)\{\w+\}"', s):
            yield "attribute", m[1], path, line(m), "dynamic prefix", []
        for m in re.finditer(r'#\[attr\(\s*("[^"]+"|[\w:]+)', s):
            yield "attribute", resolve(m[1]), path, line(m), "declared", []
        for m in re.finditer(r'#\[attr\([^)]*?legacy\s*=\s*"([^"]+)"', s):
            yield "attribute", m[1], path, line(m), "legacy", []
        for m in re.finditer(r"\b(?:log::(error|warn|info|debug|trace|log)|runner_log)!\(", s):
            if s[s.rfind("\n", 0, m.start()) + 1 : m.start()].strip().startswith("//"):
                continue
            depth = 1
            body = ""
            for t in re.finditer(r'(?s)"(?:[^"\\]|\\.)*"|[()]', s[m.end() : m.end() + 6000]):
                depth += (t[0] == "(") - (t[0] == ")")
                if not depth:
                    body = s[m.end() : m.end() + t.start()]
                    break
            literals = list(re.finditer(r'(?s)"(?:[^"\\]|\\.)*"', body))
            level = m[1] or "log"
            if lv := re.search(r"Level::(\w+)", body):
                level = lv[1].lower()
            msg = next(
                (
                    x
                    for x in literals
                    if body[: x.start()].rstrip().endswith((";", ","))
                    or not body[: x.start()].strip()
                ),
                None,
            )
            prefix = body[: msg.start()] if msg else body
            if m[1] == "log":
                prefix = prefix.replace(",\n        level,", ",")
            if not m[1]:
                prefix = prefix.partition("log::Level::")[2]
            fields = [
                resolve(k) if "::" in k or k.startswith('"') else k
                for k in re.findall(
                    r'(?:^|,)\s*\(?([\w:]+?|"[^"]+")\)?(?::[%?])?\s*(?==|,|;)', prefix
                )
            ]
            yield (
                "log",
                msg[0][1:-1] if msg else "<" + body.strip()[:95] + ">",
                path,
                line(m),
                "warning" if level == "warn" else level,
                fields,
            )


def main():
    grouped = defaultdict(lambda: defaultdict(list))
    with (OUT / "sites.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["version", "kind", "name", "path", "line", "level_or_origin", "fields"])
        for version, ref in REFS.items():
            for kind, name, path, line, level, fields in scan(sources(ref)):
                writer.writerow([version, kind, name, path, line, level, "|".join(fields)])
                grouped[kind, name][version].append(f"{path}:{line}")
                for key in fields:
                    grouped["log field", key][version].append(f"{path}:{line}")
    with (OUT / "sites.csv").open() as f, (OUT / "log_changes.csv").open("w") as out:
        by_path = defaultdict(lambda: defaultdict(list))
        for row in csv.DictReader(f):
            if row["kind"] == "log":
                by_path[row["path"]][row["version"]].append(row)
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(
            [
                "path",
                "v2_line",
                "port_line",
                "v2_message",
                "port_message",
                "v2_level",
                "port_level",
                "v2_fields",
                "port_fields",
            ]
        )
        for path, versions in sorted(by_path.items()):
            old, new = versions["v2"], versions["port"]
            if not old and not new:
                continue

            def signature(row):
                return row["name"], row["level_or_origin"], row["fields"]

            for op, i, j, k, end in SequenceMatcher(
                None, [signature(x) for x in old], [signature(x) for x in new], autojunk=False
            ).get_opcodes():
                if op == "equal":
                    continue
                for a, b in zip_longest(old[i:j], new[k:end], fillvalue={}):
                    writer.writerow(
                        [
                            path,
                            *[
                                r.get(key, "")
                                for key in ["line", "name", "level_or_origin", "fields"]
                                for r in (a, b)
                            ],
                        ]
                    )
    with (OUT / "comparison.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["kind", "name", "match", *REFS])
        for (kind, name), sites in sorted(grouped.items()):
            status = (
                "unresolved"
                if name.startswith("<") and name.endswith(">")
                else "shared"
                if "port" in sites and "main" in sites
                else "main only"
                if "main" in sites
                else "port only"
                if "port" in sites
                else "v2 only"
            )
            writer.writerow(
                [kind, name, status, *["|".join(dict.fromkeys(sites[v])) for v in REFS]]
            )
    schema = json.loads(Path("rust/otel/schema.json").read_text())
    with (OUT / "schema.csv").open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["kind", "owner", "phase", "attribute", "type", "required", "parents", "main_key_seen"]
        )
        for kind, items in schema.items():
            if not isinstance(items, list):
                continue
            for item in items:
                for phase in ["start", "end", "attributes", "labels"]:
                    for field in item.get(phase, []):
                        key = field["key"]
                        writer.writerow(
                            [
                                kind,
                                item.get("name", item.get("body")),
                                phase,
                                key,
                                field["type"],
                                field.get("required"),
                                "|".join(item.get("parents", [])),
                                bool(grouped["attribute", key]["main"]),
                            ]
                        )
    for version, ref in REFS.items():
        print(version, git("rev-parse", ref or "HEAD").decode().strip())


if __name__ == "__main__":
    main()
