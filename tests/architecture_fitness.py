"""AST-based dependency checks for the target package architecture."""

from __future__ import annotations

import ast
import importlib.util
import tokenize
from dataclasses import dataclass
from io import StringIO
from pathlib import Path

PACKAGE = "ticket_automation"
LAYERS = frozenset(
    {
        "application",
        "composition",
        "domain",
        "infrastructure",
        "presentation",
        "providers",
    }
)
CONCRETE_PROVIDER_NAMES = frozenset(
    {
        "Codex",
        "CodexCommand",
        "CodexExecution",
        "CodexExecutionFailure",
        "CodexExecutionSettings",
        "CodexExecutor",
        "CodexFailureKind",
        "CodexProcessResult",
        "CodexProcessRunner",
        "CodexSettings",
        "Sandbox",
        "SubprocessCodexRunner",
        "--ephemeral",
        "--json",
        "--model",
        "--output-schema",
        "--sandbox",
    }
)
FILESYSTEM_MODULES = frozenset(
    {"fnmatch", "glob", "os", "pathlib", "shutil", "tempfile"}
)
FLAT_GIT_MODULES = frozenset(
    {f"{PACKAGE}.git", f"{PACKAGE}.git_safety", f"{PACKAGE}.workspace_guard"}
)
FLAT_CONCRETE_RUNTIME_MODULES = frozenset(
    {
        *FLAT_GIT_MODULES,
        f"{PACKAGE}.attempts",
        f"{PACKAGE}.execution_evidence",
        f"{PACKAGE}.inspection",
        f"{PACKAGE}.persistence",
        f"{PACKAGE}.process_supervision",
        f"{PACKAGE}.run_ownership",
        f"{PACKAGE}.verification_capture",
    }
)
PROTECTED_RUNTIME_BOUNDARY_MODULES = frozenset(
    {
        f"{PACKAGE}.application.guarded_writable_operation",
        f"{PACKAGE}.application.handoff_acceptance",
    }
)
VERIFICATION_POLICY_MODULES = frozenset({f"{PACKAGE}.verification"})
LEGACY_APPLICATION_RUNTIME_MODULES = frozenset(
    {
        f"{PACKAGE}.application.agent_execution",
        f"{PACKAGE}.application.lifecycle.contracts",
        f"{PACKAGE}.application.lifecycle.correction",
        f"{PACKAGE}.application.lifecycle.handlers",
        f"{PACKAGE}.application.lifecycle.implementation",
        f"{PACKAGE}.application.lifecycle.preparation",
        f"{PACKAGE}.application.lifecycle.progress",
        f"{PACKAGE}.application.lifecycle.reporting",
        f"{PACKAGE}.application.lifecycle.resume",
        f"{PACKAGE}.application.lifecycle.review",
        f"{PACKAGE}.application.lifecycle.verification",
        f"{PACKAGE}.application.ports.handoff",
        f"{PACKAGE}.application.ports.handoff_evidence",
        f"{PACKAGE}.application.ports.reporting",
    }
)
CONCRETE_RUNTIME_SYMBOLS = frozenset(
    {
        "GitRepository",
        "InspectionBudget",
        "InspectionFailure",
        "WorkspaceSnapshot",
        "atomic_write_bytes",
        "atomic_write_json",
        "atomic_write_text",
        "exclusive_write_bytes",
        "exclusive_write_text",
        "read_json",
        "read_json_object",
        "run_owned_process",
        "run_inspection_command",
        "run_inspection_worker",
        "SubprocessVerificationRunner",
    }
)
_ALLOWED_PROTECTED_IMPORTS = frozenset(
    {
        (f"{PACKAGE}.persistence", "timestamp_now"),
    }
)
_FILESYSTEM_CALL_NAMES = frozenset(
    {
        "chmod",
        "exists",
        "glob",
        "is_dir",
        "is_file",
        "iterdir",
        "lstat",
        "mkdir",
        "open",
        "read_bytes",
        "read_text",
        "rename",
        "replace",
        "resolve",
        "rglob",
        "rmdir",
        "stat",
        "touch",
        "unlink",
        "write_bytes",
        "write_text",
    }
)
FLAT_DOMAIN_MODULES = frozenset(
    {
        f"{PACKAGE}.models",
    }
)
FLAT_APPLICATION_MODULES = frozenset(
    {
        f"{PACKAGE}.attempts",
        f"{PACKAGE}.correction_planner",
        f"{PACKAGE}.corrections",
        f"{PACKAGE}.execution_evidence",
        f"{PACKAGE}.failure_classification",
        f"{PACKAGE}.implementation",
        f"{PACKAGE}.persistence_codecs",
        f"{PACKAGE}.preflight",
        f"{PACKAGE}.resolved_config",
        f"{PACKAGE}.review",
        f"{PACKAGE}.run_ownership",
        f"{PACKAGE}.runs",
        f"{PACKAGE}.task_result_codecs",
        f"{PACKAGE}.verification",
        f"{PACKAGE}.verification_evidence",
        f"{PACKAGE}.workflow",
    }
)
LIFECYCLE_APPLICATION_MODULES = frozenset(
    {
        f"{PACKAGE}.correction_planner",
        f"{PACKAGE}.corrections",
        f"{PACKAGE}.implementation",
        f"{PACKAGE}.preflight",
        f"{PACKAGE}.review",
        f"{PACKAGE}.verification",
        f"{PACKAGE}.workflow",
    }
)


@dataclass(frozen=True)
class ImportEdge:
    importer: str
    imported_module: str
    symbol: str | None
    line: int


@dataclass(frozen=True)
class Violation:
    rule: str
    importer: str
    imported_module: str | None
    symbol: str | None
    line: int
    detail: str

    @property
    def key(self) -> tuple[str, str, str | None, str | None]:
        return (self.rule, self.importer, self.imported_module, self.symbol)

    def describe(self) -> str:
        target = self.imported_module or "<source>"
        if self.symbol is not None:
            target = f"{target}:{self.symbol}"
        return f"{self.importer}:{self.line} -> {target} [{self.rule}] {self.detail}"


ARCHITECTURE_DEBT = ()


def module_name_for_path(path: Path, package_root: Path) -> str:
    relative = path.relative_to(package_root.parent).with_suffix("")
    parts = relative.parts
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _resolve_from_module(
    importer: str, module: str | None, level: int, *, is_package: bool
) -> str:
    if level == 0:
        return module or ""
    package = importer if is_package else importer.rpartition(".")[0]
    relative_name = "." * level + (module or "")
    return importlib.util.resolve_name(relative_name, package)


def parse_imports(
    source: str, module: str, *, is_package: bool = False
) -> tuple[ImportEdge, ...]:
    tree = ast.parse(source, filename=module)
    edges: list[ImportEdge] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            edges.extend(
                ImportEdge(module, alias.name, None, node.lineno)
                for alias in node.names
            )
        elif isinstance(node, ast.ImportFrom):
            imported_module = _resolve_from_module(
                module, node.module, node.level, is_package=is_package
            )
            edges.extend(
                ImportEdge(module, imported_module, alias.name, node.lineno)
                for alias in node.names
            )
    return tuple(edges)


def _target_modules(edge: ImportEdge) -> tuple[str, ...]:
    targets = [edge.imported_module]
    if edge.symbol not in (None, "*"):
        targets.append(f"{edge.imported_module}.{edge.symbol}")
    return tuple(targets)


def _matches_module(target: str, expected: str) -> bool:
    return target == expected or target.startswith(f"{expected}.")


def _targets_layer(edge: ImportEdge, layer: str) -> bool:
    expected = f"{PACKAGE}.{layer}"
    return any(_matches_module(target, expected) for target in _target_modules(edge))


def _targets_any_module(edge: ImportEdge, modules: frozenset[str] | set[str]) -> bool:
    return any(
        _matches_module(target, expected)
        for target in _target_modules(edge)
        for expected in modules
    )


def _source_layer(module: str) -> str | None:
    if module in FLAT_DOMAIN_MODULES:
        return "domain"
    if module in FLAT_APPLICATION_MODULES:
        return "application"
    parts = module.split(".")
    if len(parts) > 1 and parts[0] == PACKAGE and parts[1] in LAYERS:
        return parts[1]
    return None


def _edge_violation(edge: ImportEdge, rule: str, detail: str) -> Violation:
    return Violation(
        rule=rule,
        importer=edge.importer,
        imported_module=edge.imported_module,
        symbol=edge.symbol,
        line=edge.line,
        detail=detail,
    )


def _has_protected_runtime_boundary(module: str) -> bool:
    if module in PROTECTED_RUNTIME_BOUNDARY_MODULES:
        return True
    return (
        module.startswith(f"{PACKAGE}.application.")
        and module not in LEGACY_APPLICATION_RUNTIME_MODULES
    )


def _import_violations(edge: ImportEdge) -> list[Violation]:
    violations: list[Violation] = []
    layer = _source_layer(edge.importer)

    if _has_protected_runtime_boundary(edge.importer):
        forbidden_module = (
            _targets_any_module(edge, FLAT_CONCRETE_RUNTIME_MODULES)
            or edge.imported_module == "subprocess"
        )
        allowed = (edge.imported_module, edge.symbol) in _ALLOWED_PROTECTED_IMPORTS
        concrete_symbol = edge.symbol in CONCRETE_RUNTIME_SYMBOLS and not any(
            _matches_module(target, f"{PACKAGE}.application.ports")
            for target in _target_modules(edge)
        )
        if (forbidden_module and not allowed) or concrete_symbol:
            violations.append(
                _edge_violation(
                    edge,
                    "application_runtime_adapter_import",
                    "protected application policy must depend on application ports",
                )
            )

    if edge.importer in VERIFICATION_POLICY_MODULES and (
        edge.imported_module == "subprocess"
        or _targets_any_module(
            edge,
            {
                f"{PACKAGE}.process_supervision",
                f"{PACKAGE}.infrastructure.verification",
            },
        )
        or edge.symbol == "SubprocessVerificationRunner"
    ):
        violations.append(
            _edge_violation(
                edge,
                "verification_execution_adapter_import",
                "verification policy must use its application execution port",
            )
        )

    if edge.symbol is not None and edge.symbol.startswith("_"):
        violations.append(
            _edge_violation(
                edge,
                "cross_module_private_import",
                "leading-underscore symbols are private to their defining module",
            )
        )
    elif edge.symbol is None and any(
        part.startswith("_") for part in edge.imported_module.split(".")
    ):
        violations.append(
            _edge_violation(
                edge,
                "cross_module_private_import",
                "leading-underscore modules are private to their containing package",
            )
        )

    if layer == "domain":
        outward = {
            "application",
            "composition",
            "infrastructure",
            "presentation",
            "providers",
        }
        if any(_targets_layer(edge, candidate) for candidate in outward):
            violations.append(
                _edge_violation(
                    edge,
                    "domain_outward_import",
                    "domain cannot import an outward layer",
                )
            )
        root_module = edge.imported_module.split(".", 1)[0]
        if root_module in FILESYSTEM_MODULES | {"subprocess", "git"} or any(
            target in FLAT_GIT_MODULES or _matches_module(target, f"{PACKAGE}.cli")
            for target in _target_modules(edge)
        ):
            violations.append(
                _edge_violation(
                    edge,
                    "domain_runtime_boundary_import",
                    "domain cannot import CLI, subprocess, filesystem, or Git modules",
                )
            )

    if (layer == "application" or edge.importer in LIFECYCLE_APPLICATION_MODULES) and (
        _targets_layer(edge, "providers") or _targets_layer(edge, "infrastructure")
    ):
        violations.append(
            _edge_violation(
                edge,
                "application_concrete_adapter_import",
                "application cannot import concrete providers or infrastructure",
            )
        )

    if layer in {"infrastructure", "providers"}:
        application_targets = [
            target
            for target in _target_modules(edge)
            if _matches_module(target, f"{PACKAGE}.application")
        ]
        if application_targets and not any(
            _matches_module(target, f"{PACKAGE}.application.ports")
            or _matches_module(target, f"{PACKAGE}.application.agent_execution")
            for target in application_targets
        ):
            rule = (
                "provider_application_implementation_import"
                if layer == "providers"
                else "infrastructure_application_implementation_import"
            )
            violations.append(
                _edge_violation(
                    edge,
                    rule,
                    f"{layer} may import application ports, not use-case implementations",
                )
            )
        if _targets_any_module(edge, LIFECYCLE_APPLICATION_MODULES):
            rule = (
                "provider_lifecycle_import"
                if layer == "providers"
                else "infrastructure_application_implementation_import"
            )
            violations.append(
                _edge_violation(
                    edge,
                    rule,
                    f"{layer} cannot import lifecycle application implementations",
                )
            )

    if (
        layer in {"application", "domain", "infrastructure", "providers"}
        or edge.importer in LIFECYCLE_APPLICATION_MODULES
    ) and (_targets_layer(edge, "presentation") or _targets_layer(edge, "composition")):
        violations.append(
            _edge_violation(
                edge,
                "inward_presentation_import",
                "inward layers and adapters cannot import presentation or composition",
            )
        )

    return violations


def _concrete_provider_name_lines(source: str) -> dict[str, int]:
    occurrences: dict[str, int] = {}
    for token in tokenize.generate_tokens(StringIO(source).readline):
        if token.type not in {tokenize.NAME, tokenize.STRING}:
            continue
        token_value = token.string.casefold()
        candidates = {
            name for name in CONCRETE_PROVIDER_NAMES if name.casefold() in token_value
        }
        for name in candidates:
            occurrences.setdefault(name, token.start[0])
    return occurrences


def violations_for_source(
    source: str, module: str, *, is_package: bool = False
) -> tuple[Violation, ...]:
    violations = [
        violation
        for edge in parse_imports(source, module, is_package=is_package)
        for violation in _import_violations(edge)
    ]
    if _source_layer(module) in {"application", "domain"}:
        for name, line in sorted(_concrete_provider_name_lines(source).items()):
            violations.append(
                Violation(
                    rule="concrete_provider_name",
                    importer=module,
                    imported_module=None,
                    symbol=name,
                    line=line,
                    detail="domain and application code must use provider-neutral names",
                )
            )
    if _has_protected_runtime_boundary(module):
        violations.extend(_protected_source_violations(source, module))
    return tuple(violations)


def _protected_source_violations(source: str, module: str) -> list[Violation]:
    tree = ast.parse(source, filename=module)
    pathlib_names: set[str] = set()
    os_names: set[str] = set()
    importlib_names: set[str] = set()
    dynamic_import_names: set[str] = {"__import__"}
    filesystem_function_names: set[str] = {"open"}
    path_values: set[str] = set()
    violations: list[Violation] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                local = alias.asname or alias.name.split(".")[0]
                if alias.name == "pathlib":
                    pathlib_names.add(local)
                if alias.name == "os":
                    os_names.add(local)
                if alias.name == "importlib":
                    importlib_names.add(local)
        elif isinstance(node, ast.ImportFrom):
            if node.module == "pathlib":
                pathlib_names.update(
                    alias.asname or alias.name
                    for alias in node.names
                    if alias.name in {"Path", "PosixPath", "WindowsPath"}
                )
            elif node.module == "importlib":
                dynamic_import_names.update(
                    alias.asname or alias.name
                    for alias in node.names
                    if alias.name == "import_module"
                )
            elif node.module == "os":
                filesystem_function_names.update(
                    alias.asname or alias.name
                    for alias in node.names
                    if alias.name in _FILESYSTEM_CALL_NAMES
                )
            elif node.module == "builtins":
                filesystem_function_names.update(
                    alias.asname or alias.name
                    for alias in node.names
                    if alias.name == "open"
                )
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            value = node.value
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if value is not None and _is_path_expression(
                value, pathlib_names, path_values
            ):
                path_values.update(
                    target.id for target in targets if isinstance(target, ast.Name)
                )
            local_targets = {
                target.id for target in targets if isinstance(target, ast.Name)
            }
            if isinstance(value, ast.Name):
                if value.id in dynamic_import_names:
                    dynamic_import_names.update(local_targets)
                if value.id in filesystem_function_names:
                    filesystem_function_names.update(local_targets)
            elif isinstance(value, ast.Attribute):
                if (
                    isinstance(value.value, ast.Name)
                    and value.value.id in importlib_names
                    and value.attr == "import_module"
                ):
                    dynamic_import_names.update(local_targets)
                if value.attr in _FILESYSTEM_CALL_NAMES and (
                    isinstance(value.value, ast.Name)
                    and (value.value.id in path_values or value.value.id in os_names)
                    or _is_path_expression(value.value, pathlib_names, path_values)
                ):
                    filesystem_function_names.update(local_targets)
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and (
                node.func.id in dynamic_import_names
                or node.func.id in filesystem_function_names
            ):
                rule = (
                    "dynamic_import_bypass"
                    if node.func.id in dynamic_import_names
                    else "application_filesystem_io"
                )
                violations.append(
                    Violation(
                        rule,
                        module,
                        None,
                        node.func.id,
                        node.lineno,
                        "protected application policy cannot perform runtime loading or I/O",
                    )
                )
            if isinstance(node.func, ast.Attribute):
                owner = node.func.value
                if (
                    isinstance(owner, ast.Name)
                    and owner.id in importlib_names
                    and node.func.attr == "import_module"
                ):
                    violations.append(
                        Violation(
                            "dynamic_import_bypass",
                            module,
                            None,
                            "import_module",
                            node.lineno,
                            "dynamic imports cannot bypass the runtime boundary",
                        )
                    )
                if node.func.attr in _FILESYSTEM_CALL_NAMES and (
                    isinstance(owner, ast.Name)
                    and (owner.id in path_values or owner.id in os_names)
                    or _is_path_expression(owner, pathlib_names, path_values)
                ):
                    violations.append(
                        Violation(
                            "application_filesystem_io",
                            module,
                            None,
                            node.func.attr,
                            node.lineno,
                            "protected application policy cannot perform filesystem I/O",
                        )
                    )
    return violations


def _is_path_expression(
    node: ast.expr,
    pathlib_names: set[str],
    path_values: set[str],
) -> bool:
    if isinstance(node, ast.Name):
        return node.id in pathlib_names or node.id in path_values
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        return _is_path_expression(node.left, pathlib_names, path_values)
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name):
            return node.func.id in pathlib_names
        return (
            isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id in pathlib_names
            and node.func.attr == "Path"
        )
    return False


def scan_package(package_root: Path) -> tuple[Violation, ...]:
    violations: list[Violation] = []
    for path in sorted(package_root.rglob("*.py")):
        module = module_name_for_path(path, package_root)
        source = path.read_text(encoding="utf-8")
        violations.extend(
            violations_for_source(source, module, is_package=path.name == "__init__.py")
        )
    return tuple(violations)
