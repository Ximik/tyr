#!/usr/bin/env python3
"""Require complete exception guards on recoverable native exports.

The exports and their results come from `.lake/build/ffi/tyr_ffi_results.tsv`,
which `GenerateFfiHeader` writes from the compiled extern declarations during
`lake build`. Every extern returning `IO` or `Except` is in scope, except those of
`OUT_OF_SCOPE`. Every native definition of one, including inactive platform
branches, must contain only a tryCall (Except) or ioCall (IO) return with a
literal context and reference-capture lambda. tryCall converts only data
failures and lets the rest abort. This forbids throwable work in argument
evaluation before the guard as well as statements before/after it. An extern
returning a type variable cannot return; its definition must only report and
abort.

This is a conservative source convention check, complementary to the generated FFI header
and native runtime tests. It does not prove C++ exception interoperability or
the implementation of tyr_try_result.h. Macro-generated exports require explicit
scanner support rather than silently passing.
"""

import argparse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import re
import sys


ROOT = Path(__file__).resolve().parents[3]
NATIVE_SUFFIXES = {".cpp", ".cc", ".cxx", ".cu", ".mm", ".c", ".h", ".hpp"}
# Modules whose IO externs are not yet held to this convention.
OUT_OF_SCOPE = {"Tyr.Core.FFI.OwnedKV", "Tyr.Core.FFI.AppleAudioInput", "Tyr.Core.FFI.AppleAudioOutput"}
RESULTS = Path(".lake/build/ffi/tyr_ffi_results.tsv")
FIXED_ABORT_BODY = [
    "std", "::", "fprintf", "(", "stderr", ",", "<string>", ",",
    "lean_string_cstr", "(", "message", ")", ")", ";",
    "std", "::", "fflush", "(", "stderr", ")", ";",
    "std", "::", "abort", "(", ")", ";",
]

# These build configurations only construct a fixed Lean IO.error; they run no
# C++/LibTorch operation. The body still has to match FIXED_IO_ERROR exactly.
FIXED_ERROR_STUBS = {
    ("cc/src/tyr_media_stub.cpp", "lean_torch_media_load_image_patchified"),
    ("cc/src/tyr_media_stub.cpp", "lean_torch_media_load_video_patchified"),
    ("cc/src/tyr_media_stub.cpp", "lean_torch_media_load_image_patch_grid_gemma4"),
    ("cc/src/apple_vl_processor.mm", "lean_torch_media_load_image_patchified"),
    ("cc/src/apple_vl_processor.mm", "lean_torch_media_load_video_patchified"),
    ("cc/src/tyr_laguna_moe.cu", "lean_torch_laguna_moe_fp4_forward"),
}
FIXED_IO_ERROR = [
    "return", "lean_io_result_mk_error", "(", "lean_mk_io_user_error", "(",
    "lean_mk_string", "(", "<string>", ")", ")", ")", ";",
]


@dataclass(frozen=True)
class Token:
    text: str
    line: int


@dataclass(frozen=True)
class Export:
    symbol: str
    carrier: str
    module: str


@dataclass(frozen=True)
class Definition:
    symbol: str
    path: str
    line: int
    body: tuple[Token, ...]


def tokens(source: str) -> list[Token]:
    """Lex delimiters without interpreting comments or quoted text as code."""
    result = []
    i = 0
    line = 1
    while i < len(source):
        start, start_line = i, line
        if source[i].isspace():
            i += 1
        elif source.startswith("//", i):
            end = source.find("\n", i)
            i = len(source) if end < 0 else end
        elif source.startswith("/*", i):
            end = source.find("*/", i + 2)
            if end < 0:
                raise ValueError(f"line {start_line}: unterminated comment")
            i = end + 2
        elif source.startswith('R"', i):
            match = re.match(r'R"([^\s()\\]{0,16})\(', source[i:])
            if not match:
                raise ValueError(f"line {line}: unsupported C++ raw string")
            closing = ")" + match[1] + '"'
            end = source.find(closing, i + match.end())
            if end < 0:
                raise ValueError(f"line {line}: unterminated C++ raw string")
            i = end + len(closing)
            result.append(Token("<string>", line))
        elif source[i] in "\"'":
            quote = source[i]
            i += 1
            while i < len(source) and source[i] != quote:
                i += 2 if source[i] == "\\" else 1
            if i >= len(source):
                raise ValueError(f"line {line}: unterminated quoted literal")
            i += 1
            result.append(Token("<string>" if quote == '"' else "<char>", line))
        else:
            match = re.match(r"[\w']+|::|:=|=>|->|[^\s]", source[i:])
            if not match:
                raise ValueError(f"line {line}: unsupported token")
            result.append(Token(match[0], line))
            i += len(match[0])
        line += source[start:i].count("\n")
    return result


def group_end(ts: list[Token] | tuple[Token, ...], start: int) -> int:
    pairs = {"(": ")", "[": "]", "{": "}"}
    stack = [pairs[ts[start].text]]
    for i in range(start + 1, len(ts)):
        value = ts[i].text
        if value in pairs:
            stack.append(pairs[value])
        elif value in pairs.values():
            if value != stack.pop():
                raise ValueError(f"line {ts[i].line}: mismatched delimiter {value}")
            if not stack:
                return i
    raise ValueError(f"line {ts[start].line}: unclosed delimiter {ts[start].text}")


def read_exports(root: Path) -> dict[str, Export]:
    """The in-scope exports whose result is IO, Except or NoReturn."""
    path = root / RESULTS
    if not path.exists():
        raise FileNotFoundError(f"{RESULTS} is missing; run lake build first")
    exports = {}
    for line in path.read_text().splitlines():
        symbol, carrier, module = line.split("\t")
        if carrier != "pure" and module not in OUT_OF_SCOPE:
            exports[symbol] = Export(symbol, carrier, module)
    return exports


def native_definitions(source: str, path: str, symbols: set[str]) -> list[Definition]:
    ts = tokens(source)
    definitions = []
    for i, token in enumerate(ts):
        if token.text not in symbols:
            continue
        if i + 1 >= len(ts) or ts[i + 1].text != "(":
            raise ValueError(f"line {token.line}: unsupported use of recoverable export {token.text}; "
                             "macro-generated definitions require explicit audit support")
        end = group_end(ts, i + 1)
        body = end + 1
        # Find definitions independently of their return spelling. Requiring a
        # lean_object* prefix would silently miss an unguarded platform variant
        # using a typedef or `auto f(...) -> lean_object*` whenever another
        # platform already supplied one recognized definition.
        while body < len(ts):
            if ts[body].text in {"noexcept", "throw", "__attribute__", "__declspec"}:
                body += 1
                if body < len(ts) and ts[body].text == "(":
                    body = group_end(ts, body) + 1
            elif ts[body].text == "[":  # standard [[attributes]]
                body = group_end(ts, body) + 1
            else:
                break
        if body < len(ts) and ts[body].text == "->":
            body += 1
            while body < len(ts) and ts[body].text not in {"{", ";"}:
                if ts[body].text in {"(", "["}:
                    body = group_end(ts, body) + 1
                else:
                    body += 1
        if body < len(ts) and ts[body].text == "{":
            close = group_end(ts, body)
            definitions.append(Definition(token.text, path, token.line, tuple(ts[body + 1:close])))
        elif body >= len(ts) or re.fullmatch(r"[\w']+", ts[body].text):
            raise ValueError(f"line {token.line}: unsupported declaration/use of {token.text}; "
                             "extend native definition discovery instead of skipping this variant")
        # A declaration ending in ';' is not an implementation. Other expression
        # punctuation can follow calls, but never an unadorned function header.
    return definitions


def guarded_body(body: tuple[Token, ...], carrier: str) -> bool:
    wrappers = ["ioCall"] if carrier == "IO" else ["tryCall"]
    for wrapper in wrappers:
        prefix = ["return", "tyr", "::", wrapper, "(", "<string>", ",", "[", "&", "]", "{"]
        if [t.text for t in body[:len(prefix)]] == prefix:
            end = group_end(body, len(prefix) - 1)
            return [t.text for t in body[end + 1:]] == [")", ";"]
    return False


def audit(root: Path) -> tuple[list[str], Counter]:
    errors = []
    exports = read_exports(root)
    if not exports:
        errors.append("No recoverable extern declarations found")
    implementations = {symbol: [] for symbol in exports}
    for path in sorted((root / "cc/src").rglob("*")):
        if path.suffix not in NATIVE_SUFFIXES:
            continue
        label = path.relative_to(root).as_posix()
        try:
            for definition in native_definitions(path.read_text(), label, set(exports)):
                implementations[definition.symbol].append(definition)
        except (OSError, ValueError) as error:
            errors.append(f"{label}: {error}")
    counts = Counter(export.carrier for export in exports.values())
    for symbol, export in sorted(exports.items()):
        source = f"{export.module} ({export.carrier})"
        if not implementations[symbol]:
            errors.append(f"{source}: no recognized native definition for {symbol}")
        for definition in implementations[symbol]:
            if export.carrier == "NoReturn":
                if [t.text for t in definition.body] == FIXED_ABORT_BODY:
                    counts["noreturn definitions"] += 1
                else:
                    errors.append(
                        f"{definition.path}:{definition.line}: {symbol} from {source} must contain only "
                        "fprintf of the borrowed message, fflush(stderr), and std::abort()")
                continue
            if guarded_body(definition.body, export.carrier):
                counts["guarded definitions"] += 1
                continue
            if (export.carrier == "IO" and (definition.path, symbol) in FIXED_ERROR_STUBS
                    and [t.text for t in definition.body] == FIXED_IO_ERROR):
                counts["fixed-error stubs"] += 1
                continue
            wrapper = "ioCall" if export.carrier == "IO" else "tryCall"
            errors.append(
                f"{definition.path}:{definition.line}: {symbol} from {source} must contain only "
                f'return tyr::{wrapper}("literal context", [&] {{ ... }}); '
                "(no work before the guard, computed context, or initializing captures)")
    return errors, counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="repository root")
    args = parser.parse_args()
    try:
        errors, counts = audit(args.root.resolve())
    except FileNotFoundError as error:
        print(error, file=sys.stderr)
        return 1
    if errors:
        print("FFI recovery check failed:\n" + "\n".join(errors), file=sys.stderr)
        return 1
    print("FFI recovery check passed: " + ", ".join(f"{count} {kind}" for kind, count in sorted(counts.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
