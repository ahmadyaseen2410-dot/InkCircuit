"""Dependency-free evaluator for the JSON Schema assertions used by this project.

The implementation covers the Draft 2020-12 assertion keywords used by the
checked-in contracts, including local and registered schema references.
"""
import json
import math
import re
from datetime import date, datetime, time
from pathlib import Path


SCHEMA_DIR = Path(__file__).resolve().parent / "schemas"


class SchemaRegistry:
    def __init__(self, schema_dir=None):
        self.schema_dir = Path(schema_dir or SCHEMA_DIR)
        self.documents = {}
        self.ids = {}
        for path in sorted(self.schema_dir.glob("*.schema.json")):
            document = json.loads(path.read_text(encoding="utf-8"))
            self.documents[path.name] = document
            if document.get("$id"):
                self.ids[document["$id"]] = document

    def schema(self, name):
        if name in self.documents:
            return self.documents[name]
        path = self.schema_dir / name
        document = json.loads(path.read_text(encoding="utf-8"))
        self.documents[name] = document
        if document.get("$id"):
            self.ids[document["$id"]] = document
        return document


class SchemaValidator:
    def __init__(self, registry=None, max_errors=200):
        self.registry = registry or SchemaRegistry()
        self.max_errors = max_errors
        self.errors = []

    def validate(self, instance, schema_name):
        self.errors = []
        root = self.registry.schema(schema_name)
        self._walk(instance, root, root, "", "", 0)
        return list(self.errors)

    def _error(self, instance_path, schema_path, message):
        if len(self.errors) < self.max_errors:
            self.errors.append({"code": "SCHEMA_VALIDATION_FAILED", "severity": "error",
                                "message": message, "instance_path": instance_path or "/",
                                "schema_path": schema_path or "/"})

    @staticmethod
    def _pointer(document, fragment):
        if not fragment:
            return document
        if not fragment.startswith("/"):
            raise KeyError("unsupported schema anchor: " + fragment)
        value = document
        for part in fragment[1:].split("/"):
            key = part.replace("~1", "/").replace("~0", "~")
            value = value[int(key)] if isinstance(value, list) else value[key]
        return value

    def _resolve(self, ref, current_doc):
        if ref.startswith("#"):
            return current_doc, ref[1:]
        target, marker, fragment = ref.partition("#")
        document = self.registry.ids.get(target)
        if document is None:
            document = self.registry.documents.get(target)
        if document is None:
            raise KeyError("schema reference is not registered: " + target)
        return document, fragment if marker else ""

    def _walk(self, value, schema, document, instance_path, schema_path, depth):
        if len(self.errors) >= self.max_errors:
            return
        if not isinstance(schema, dict):
            self._error(instance_path, schema_path, "schema position must contain an object")
            return
        if depth > 100:
            self._error(instance_path, schema_path, "schema recursion limit exceeded")
            return
        if "$ref" in schema:
            try:
                target_doc, fragment = self._resolve(schema["$ref"], document)
                target_schema = self._pointer(target_doc, fragment)
                self._walk(value, target_schema, target_doc, instance_path,
                           schema_path + "/$ref", depth + 1)
            except (KeyError, IndexError, ValueError, TypeError) as exc:
                self._error(instance_path, schema_path + "/$ref", str(exc))

        for index, child in enumerate(schema.get("allOf", [])):
            self._walk(value, child, document, instance_path, f"{schema_path}/allOf/{index}", depth + 1)
        for keyword in ("anyOf", "oneOf"):
            choices = schema.get(keyword)
            if choices is not None:
                matches = [self._matches(value, child, document, depth + 1) for child in choices]
                valid = any(matches) if keyword == "anyOf" else sum(matches) == 1
                if not valid:
                    self._error(instance_path, schema_path + "/" + keyword,
                                f"must satisfy {'at least one' if keyword == 'anyOf' else 'exactly one'} alternative")
        if "not" in schema and self._matches(value, schema["not"], document, depth + 1):
            self._error(instance_path, schema_path + "/not", "must not satisfy the prohibited schema")
        if "if" in schema:
            branch = "then" if self._matches(value, schema["if"], document, depth + 1) else "else"
            if branch in schema:
                self._walk(value, schema[branch], document, instance_path, schema_path + "/" + branch, depth + 1)

        expected = schema.get("type")
        if expected is not None:
            valid_types = expected if isinstance(expected, list) else [expected]
            if not any(self._is_type(value, name) for name in valid_types):
                self._error(instance_path, schema_path + "/type", "must be of type " + " or ".join(valid_types))
                return
        if "const" in schema and not self._json_equal(value, schema["const"]):
            self._error(instance_path, schema_path + "/const", "does not match the required constant")
        if "enum" in schema and not any(self._json_equal(value, item) for item in schema["enum"]):
            self._error(instance_path, schema_path + "/enum", "value is not in the allowed set")

        if isinstance(value, str):
            if len(value) < schema.get("minLength", 0):
                self._error(instance_path, schema_path + "/minLength", "string is shorter than minLength")
            if "maxLength" in schema and len(value) > schema["maxLength"]:
                self._error(instance_path, schema_path + "/maxLength", "string is longer than maxLength")
            if "pattern" in schema and re.search(schema["pattern"], value) is None:
                self._error(instance_path, schema_path + "/pattern", "string does not match pattern")
            self._check_format(value, schema.get("format"), instance_path, schema_path)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if not math.isfinite(value):
                self._error(instance_path, schema_path, "number must be finite")
            for key, predicate, message in (
                ("minimum", lambda n, b: n < b, "number is below minimum"),
                ("maximum", lambda n, b: n > b, "number is above maximum"),
                ("exclusiveMinimum", lambda n, b: n <= b, "number must be above exclusiveMinimum"),
                ("exclusiveMaximum", lambda n, b: n >= b, "number must be below exclusiveMaximum"),
            ):
                if key in schema and predicate(value, schema[key]):
                    self._error(instance_path, schema_path + "/" + key, message)
            if "multipleOf" in schema:
                quotient = value / schema["multipleOf"]
                if not math.isclose(quotient, round(quotient), rel_tol=1e-10, abs_tol=1e-10):
                    self._error(instance_path, schema_path + "/multipleOf", "number is not a multipleOf the required value")

        if isinstance(value, list):
            if len(value) < schema.get("minItems", 0):
                self._error(instance_path, schema_path + "/minItems", "array has fewer than minItems")
            if "maxItems" in schema and len(value) > schema["maxItems"]:
                self._error(instance_path, schema_path + "/maxItems", "array has more than maxItems")
            if schema.get("uniqueItems"):
                encoded = [json.dumps(item, sort_keys=True, ensure_ascii=False) for item in value]
                if len(encoded) != len(set(encoded)):
                    self._error(instance_path, schema_path + "/uniqueItems", "array items must be unique")
            if isinstance(schema.get("items"), dict):
                for index, item in enumerate(value):
                    self._walk(item, schema["items"], document, f"{instance_path}/{index}",
                               schema_path + "/items", depth + 1)
            if "contains" in schema:
                if not any(self._matches(item, schema["contains"], document, depth + 1) for item in value):
                    self._error(instance_path, schema_path + "/contains", "array must contain a matching item")

        if isinstance(value, dict):
            if len(value) < schema.get("minProperties", 0):
                self._error(instance_path, schema_path + "/minProperties", "object has fewer than minProperties")
            if "maxProperties" in schema and len(value) > schema["maxProperties"]:
                self._error(instance_path, schema_path + "/maxProperties", "object has more than maxProperties")
            for required in schema.get("required", []):
                if required not in value:
                    self._error(instance_path, schema_path + "/required", "missing required property: " + required)
            properties = schema.get("properties", {})
            patterns = schema.get("patternProperties", {})
            for key, child_value in value.items():
                child_path = instance_path + "/" + self._escape(key)
                matched = False
                if key in properties:
                    matched = True
                    self._walk(child_value, properties[key], document, child_path,
                               schema_path + "/properties/" + self._escape(key), depth + 1)
                for pattern, child_schema in patterns.items():
                    if re.search(pattern, key):
                        matched = True
                        self._walk(child_value, child_schema, document, child_path,
                                   schema_path + "/patternProperties/" + self._escape(pattern), depth + 1)
                if not matched:
                    extra = schema.get("additionalProperties", True)
                    if extra is False:
                        self._error(child_path, schema_path + "/additionalProperties", "property is not allowed: " + key)
                    elif isinstance(extra, dict):
                        self._walk(child_value, extra, document, child_path,
                                   schema_path + "/additionalProperties", depth + 1)
            for name, dependencies in schema.get("dependentRequired", {}).items():
                if name in value:
                    for dependency in dependencies:
                        if dependency not in value:
                            self._error(instance_path, schema_path + "/dependentRequired", f"{name} requires property {dependency}")
            for name, dependent_schema in schema.get("dependentSchemas", {}).items():
                if name in value:
                    self._walk(value, dependent_schema, document, instance_path,
                               schema_path + "/dependentSchemas/" + self._escape(name), depth + 1)

    def _matches(self, value, schema, document, depth):
        start = len(self.errors)
        self._walk(value, schema, document, "", "", depth)
        matched = len(self.errors) == start
        del self.errors[start:]
        return matched

    @staticmethod
    def _is_type(value, expected):
        return {
            "null": value is None,
            "boolean": isinstance(value, bool),
            "object": isinstance(value, dict),
            "array": isinstance(value, list),
            "string": isinstance(value, str),
            "integer": isinstance(value, int) and not isinstance(value, bool),
            "number": isinstance(value, (int, float)) and not isinstance(value, bool),
        }.get(expected, False)

    @staticmethod
    def _json_equal(left, right):
        if isinstance(left, bool) != isinstance(right, bool):
            return False
        return type(left) is type(right) and left == right

    def _check_format(self, value, fmt, instance_path, schema_path):
        if not fmt:
            return
        try:
            if fmt == "date-time":
                datetime.fromisoformat(value.replace("Z", "+00:00"))
            elif fmt == "date":
                date.fromisoformat(value)
            elif fmt == "time":
                time.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            self._error(instance_path, schema_path + "/format", "string is not a valid " + fmt)

    @staticmethod
    def _escape(value):
        return str(value).replace("~", "~0").replace("/", "~1")


def validate(instance, schema_name, schema_dir=None):
    return SchemaValidator(SchemaRegistry(schema_dir)).validate(instance, schema_name)
