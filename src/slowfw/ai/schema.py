"""JSON Schema compilation and structured output parsing for AI tools & agents.

Reuses :mod:`slowfw.validation` so the same Python type annotations, DTOs
(dataclasses, ``TypedDict``, Pydantic), and ``Annotated[..., Query/Param]``
constraints that validate HTTP requests also generate LLM tool schemas, MCP
``inputSchema`` documents, and structured-output validators.
"""

from __future__ import annotations

import inspect
import json
import re
import typing as t
from dataclasses import dataclass, field

from ..background import BackgroundTasks
from ..exceptions import ConfigurationError, ValidationError
from ..execution import ExecutionContext
from ..params import Depends, Inject, Param
from ..request import Request
from ..response import Response
from ..validation import FieldError, coerce, json_schema_for, validate_param

__all__ = [
    "FunctionSchema",
    "ParamSchema",
    "coerce_tool_args",
    "extract_json_block",
    "parse_docstring_params",
    "parse_structured_output",
    "schema_from_callable",
]

_EMPTY = inspect.Parameter.empty
_SKIP_TYPES = (Request, Response, ExecutionContext, BackgroundTasks)
_FENCE_RE = re.compile(r"```(?:json)?\s*\n(.*?)\n```", re.DOTALL | re.IGNORECASE)
_SPHINX_PARAM_RE = re.compile(r"^\s*:param\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*:\s*(.+)$")
_GOOGLE_PARAM_RE = re.compile(r"^\s+([a-zA-Z_][a-zA-Z0-9_]*)(?:\s*\([^)]*\))?\s*:\s*(.+)$")


@dataclass(slots=True)
class ParamSchema:
    """One LLM/MCP-visible parameter on a tool or prompt."""

    name: str
    annotation: t.Any
    required: bool
    default: t.Any = _EMPTY
    param: Param | None = None
    description: str | None = None


@dataclass
class FunctionSchema:
    """Compiled schema and metadata for a callable."""

    name: str
    description: str
    parameters: list[ParamSchema] = field(default_factory=list)
    injected: dict[str, tuple[str, t.Any]] = field(default_factory=dict)
    input_schema: dict[str, t.Any] = field(default_factory=dict)
    output_annotation: t.Any = None
    output_schema: dict[str, t.Any] | None = None


def parse_docstring_params(doc: str | None) -> tuple[str, dict[str, str]]:
    """Extract a clean summary/description and per-parameter docs.

    Supports both reST ``:param name: desc`` and Google ``Args:`` blocks.
    """
    if not doc:
        return "", {}
    cleaned = inspect.cleandoc(doc)
    lines = cleaned.splitlines()
    params: dict[str, str] = {}
    body_lines: list[str] = []
    in_args = False

    for line in lines:
        stripped = line.strip()
        if stripped.lower() in ("args:", "arguments:", "parameters:"):
            in_args = True
            continue
        if in_args:
            if stripped and not line.startswith((" ", "\t")):
                in_args = False
            else:
                match = _GOOGLE_PARAM_RE.match(line)
                if match:
                    params[match.group(1)] = match.group(2).strip()
                    continue
        sphinx_match = _SPHINX_PARAM_RE.match(line)
        if sphinx_match:
            params[sphinx_match.group(1)] = sphinx_match.group(2).strip()
            continue
        if stripped.startswith((":return", ":rtype", ":raises")):
            continue
        if not in_args:
            body_lines.append(line)

    description = "\n".join(body_lines).strip()
    return description, params


def _unwrap_annotated(
    annotation: t.Any,
) -> tuple[t.Any, Param | Depends | Inject | None, str | None]:
    """Return ``(inner_type, slowfw_marker, doc_hint)`` from ``Annotated[...]``."""
    if t.get_origin(annotation) is not t.Annotated:
        return annotation, None, None
    inner, *metadata = t.get_args(annotation)
    marker: Param | Depends | Inject | None = None
    doc_hint: str | None = None
    for item in metadata:
        if isinstance(item, (Param, Depends, Inject)):
            marker = item
        elif isinstance(item, str) and doc_hint is None:
            doc_hint = item
    return inner, marker, doc_hint


def _apply_constraints(schema: dict[str, t.Any], marker: Param | None) -> dict[str, t.Any]:
    if marker is None:
        return schema
    mapping = {
        "ge": "minimum",
        "le": "maximum",
        "gt": "exclusiveMinimum",
        "lt": "exclusiveMaximum",
        "min_length": "minLength",
        "max_length": "maxLength",
        "pattern": "pattern",
    }
    for attr, keyword in mapping.items():
        val = getattr(marker, attr, None)
        if val is not None:
            schema[keyword] = val
    if marker.title:
        schema["title"] = marker.title
    if marker.description:
        schema["description"] = marker.description
    if marker.examples:
        schema["examples"] = list(marker.examples)
    return schema


def schema_from_callable(
    func: t.Callable[..., t.Any],
    *,
    name: str | None = None,
    description: str | None = None,
    container_tokens: t.Collection[t.Any] = (),
    include_output_schema: bool = True,
) -> FunctionSchema:
    """Analyse ``func`` once and build its JSON Schema representation.

    Framework-injected parameters (``Request``, ``Response``,
    ``ExecutionContext``, ``BackgroundTasks``, ``Depends(...)``,
    ``Inject(...)``, and registered DI container tokens) are excluded from the
    external ``input_schema`` and tracked separately in ``injected``.
    """
    try:
        sig = inspect.signature(func)
    except (TypeError, ValueError) as exc:
        raise ConfigurationError(f"Cannot inspect AI callable {func!r}: {exc}") from exc

    hint_target: t.Any = func
    if not (inspect.isfunction(func) or inspect.ismethod(func)):
        hint_target = type(func).__call__ if callable(func) else func
    try:
        hints = t.get_type_hints(hint_target, include_extras=True)
    except Exception as exc:
        raise ConfigurationError(
            f"Could not resolve type hints for {getattr(func, '__qualname__', func)!r}: {exc}. "
            "Ensure all annotated types are importable at runtime."
        ) from exc

    doc_desc, doc_params = parse_docstring_params(inspect.getdoc(func))
    final_name = str(name or getattr(func, "__name__", "tool"))
    final_desc = description if description is not None else doc_desc

    defs: dict[str, t.Any] = {}
    properties: dict[str, t.Any] = {}
    required: list[str] = []
    params: list[ParamSchema] = []
    injected: dict[str, tuple[str, t.Any]] = {}

    for index, (pname, parameter) in enumerate(sig.parameters.items()):
        if index == 0 and pname in ("self", "cls"):
            continue
        if parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
            continue

        raw_ann = hints.get(pname, parameter.annotation)
        ann, ann_marker, doc_hint = _unwrap_annotated(raw_ann)
        default = parameter.default
        marker = ann_marker or (default if isinstance(default, (Param, Depends, Inject)) else None)

        # Framework / DI injection detection.
        if isinstance(marker, Depends):
            dep = marker.dependency if marker.dependency is not None else ann
            injected[pname] = ("depends", dep)
            continue
        if isinstance(marker, Inject):
            injected[pname] = ("inject", marker.token or ann)
            continue
        if ann in _SKIP_TYPES:
            kind = {
                Request: "request",
                Response: "response",
                ExecutionContext: "context",
                BackgroundTasks: "background",
            }[ann]
            injected[pname] = (kind, ann)
            continue
        if ann is not _EMPTY and ann in container_tokens:
            injected[pname] = ("inject", ann)
            continue

        param_marker = marker if isinstance(marker, Param) else None
        is_req = default is _EMPTY if param_marker is None else param_marker.required
        param_desc = (
            (param_marker.description if param_marker and param_marker.description else None)
            or doc_hint
            or doc_params.get(pname)
        )

        prop_schema = json_schema_for(ann, defs) if ann is not _EMPTY else {}
        if not prop_schema:
            prop_schema = {"type": "string"} if ann is str else {}
        prop_schema = _apply_constraints(prop_schema, param_marker)
        if param_desc and "description" not in prop_schema:
            prop_schema["description"] = param_desc
        if not is_req:
            fallback_default = (
                param_marker.get_default()
                if (param_marker is not None and param_marker.default_factory is None)
                else (None if default is _EMPTY or isinstance(default, Param) else default)
            )
            if fallback_default is not None and "default" not in prop_schema:
                prop_schema["default"] = fallback_default

        properties[pname] = prop_schema
        if is_req:
            required.append(pname)
        params.append(
            ParamSchema(
                name=pname,
                annotation=ann,
                required=is_req,
                default=default
                if not isinstance(default, Param)
                else param_marker.default
                if param_marker
                else _EMPTY,
                param=param_marker,
                description=param_desc,
            )
        )

    input_schema: dict[str, t.Any] = {
        "type": "object",
        "properties": properties,
        "additionalProperties": False,
    }
    if required:
        input_schema["required"] = required
    if defs:
        input_schema["$defs"] = defs

    output_ann = hints.get("return")
    output_schema: dict[str, t.Any] | None = None
    if include_output_schema and output_ann is not None and output_ann is not type(None):
        out_defs: dict[str, t.Any] = {}
        fragment = json_schema_for(output_ann, out_defs)
        if fragment:
            output_schema = dict(fragment)
            if out_defs:
                output_schema["$defs"] = out_defs

    return FunctionSchema(
        name=final_name,
        description=final_desc,
        parameters=params,
        injected=injected,
        input_schema=input_schema,
        output_annotation=output_ann,
        output_schema=output_schema,
    )


def coerce_tool_args(
    schema: FunctionSchema, raw_args: t.Mapping[str, t.Any] | None
) -> dict[str, t.Any]:
    """Validate and coerce incoming JSON arguments against ``schema``."""
    incoming = dict(raw_args or {})
    errors: list[dict[str, t.Any]] = []
    coerced: dict[str, t.Any] = {}

    for spec in schema.parameters:
        loc = ("arguments", spec.name)
        if spec.name not in incoming:
            if spec.required:
                errors.append(FieldError(loc, "Argument is required", "missing").as_dict())
            elif spec.param is not None and spec.param.default_factory is not None:
                coerced[spec.name] = spec.param.get_default()
            elif spec.default is not _EMPTY:
                coerced[spec.name] = spec.default
            continue
        try:
            value = coerce(incoming[spec.name], spec.annotation, loc)
            if spec.param is not None:
                value = validate_param(value, spec.param, loc)
            coerced[spec.name] = value
        except FieldError as exc:
            errors.append(exc.as_dict())
        except ValidationError as exc:
            errors.extend(exc.errors)

    if errors:
        raise ValidationError(errors)
    return coerced


def extract_json_block(text: str) -> str:
    """Extract JSON from a raw string or a markdown ```json fenced block."""
    stripped = text.strip()
    match = _FENCE_RE.search(stripped)
    if match:
        return match.group(1).strip()
    # Fall back to slicing the outermost JSON object/array when LLMs add prose.
    first_obj = stripped.find("{")
    last_obj = stripped.rfind("}")
    if first_obj != -1 and last_obj > first_obj:
        return stripped[first_obj : last_obj + 1]
    first_arr = stripped.find("[")
    last_arr = stripped.rfind("]")
    if first_arr != -1 and last_arr > first_arr:
        return stripped[first_arr : last_arr + 1]
    return stripped


def parse_structured_output(raw: str | t.Any, model_type: type[t.Any]) -> t.Any:
    """Parse and validate an LLM output against ``model_type``.

    Accepts either an already-decoded Python object or a raw text string
    (optionally wrapped in markdown code fences).
    """
    if isinstance(raw, str):
        candidate_str = extract_json_block(raw)
        try:
            data = json.loads(candidate_str)
        except json.JSONDecodeError as exc:
            raise ValidationError(
                [
                    FieldError(
                        ("output",),
                        f"Output is not valid JSON: {exc}",
                        "json_decode_error",
                    ).as_dict()
                ]
            ) from exc
    else:
        data = raw

    try:
        return coerce(data, model_type, ("output",))
    except FieldError as exc:
        raise ValidationError([exc.as_dict()]) from exc
