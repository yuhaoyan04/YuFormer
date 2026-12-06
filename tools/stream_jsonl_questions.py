"""Validate JSONL while retaining only one top-level text field.

Large unused test/solution strings are validated and discarded in64K character
chunks. No whole-line allocation, optional dependencies or partial-JSON success.
"""
import json
from pathlib import Path
import re

STRING_EVENT = re.compile(r'["\\\x00-\x1f]')
NUMBER = re.compile(r'-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?\Z')
HEX = frozenset('0123456789abcdefABCDEF')
MAX_DEPTH = 64
MAX_NUMBER_CHARS = 4096
MAX_CAPTURE_BYTES = 6*(1 << 20)+2
MAX_KEY_CAPTURE_BYTES = 6*4096+2


class Reader:
    def __init__(self, handle, chunk_chars=65536):
        if type(chunk_chars) is not int or chunk_chars < 1:
            raise ValueError('positive streaming character chunk required')
        self.handle, self.chunk_chars = handle, chunk_chars
        self.buffer, self.position = '', 0

    def peek(self):
        if self.position == len(self.buffer):
            self.buffer = self.handle.read(self.chunk_chars)
            self.position = 0
        return self.buffer[self.position] if self.buffer else ''

    def take(self):
        value = self.peek()
        if value:
            self.position += 1
        return value

    def space(self):
        while self.peek() and self.peek() in ' \t\r':
            self.position += 1

    def expect(self, token):
        for char in token:
            if self.take() != char:
                raise ValueError('malformed reference JSON token')

    def string(self, capture=False, maximum=MAX_CAPTURE_BYTES):
        self.expect('"')
        pieces, size = (['"'] if capture else None), 1

        def append(piece):
            nonlocal size
            if capture:
                size += len(piece.encode('utf-8'))
                if size > maximum:
                    raise ValueError('captured reference JSON string exceeds byte budget')
                pieces.append(piece)

        while True:
            if not self.peek():
                raise ValueError('unterminated reference JSON string')
            match = STRING_EVENT.search(self.buffer, self.position)
            end = match.start() if match else len(self.buffer)
            if capture:
                append(self.buffer[self.position:end])
            self.position = end
            if match is None:
                continue
            event = self.take()
            append(event)
            if event == '"':
                return json.loads(''.join(pieces)) if capture else None
            if event != '\\':
                raise ValueError('unescaped control character in reference JSON string')
            escape = self.take()
            if not escape or escape not in '"\\/bfnrtu':
                raise ValueError('invalid reference JSON escape')
            append(escape)
            if escape == 'u':
                digits = ''.join(self.take() for _ in range(4))
                if len(digits) != 4 or any(c not in HEX for c in digits):
                    raise ValueError('invalid reference Unicode escape')
                append(digits)

    def value(self, depth):
        if depth > MAX_DEPTH:
            raise ValueError('reference JSON nesting exceeds budget')
        self.space()
        char = self.peek()
        if char == '"':
            self.string()
        elif char == '{':
            self.object(depth)
        elif char == '[':
            self.take(); self.space()
            if self.peek() == ']':
                self.take(); return
            while True:
                self.value(depth+1); self.space()
                separator = self.take()
                if separator == ']':
                    return
                if separator != ',':
                    raise ValueError('malformed reference JSON array')
        elif char in ('t', 'f', 'n'):
            self.expect({'t': 'true', 'f': 'false', 'n': 'null'}[char])
        elif char and char in '-0123456789':
            pieces = []
            while self.peek() and self.peek() not in ',]} \t\r\n':
                pieces.append(self.take())
                if len(pieces) > MAX_NUMBER_CHARS:
                    raise ValueError('reference JSON number exceeds token budget')
            if not NUMBER.fullmatch(''.join(pieces)):
                raise ValueError('invalid reference JSON number')
        else:
            raise ValueError('unsupported or missing reference JSON value')

    def object(self, depth, selected=None):
        if depth > MAX_DEPTH:
            raise ValueError('reference JSON nesting exceeds budget')
        self.expect('{'); self.space()
        found, value = False, None
        if self.peek() == '}':
            self.take()
        else:
            while True:
                self.space()
                if self.peek() != '"':
                    raise ValueError('reference JSON object key must be text')
                key = self.string(selected is not None, MAX_KEY_CAPTURE_BYTES)
                self.space(); self.expect(':'); self.space()
                if selected is not None and key == selected:
                    if found or self.peek() != '"':
                        raise ValueError('duplicate or nontext reference question field')
                    value, found = self.string(True, MAX_CAPTURE_BYTES), True
                else:
                    self.value(depth+1)
                self.space(); separator = self.take()
                if separator == '}':
                    break
                if separator != ',':
                    raise ValueError('malformed reference JSON object')
        if selected is not None and not found:
            raise ValueError('missing reference question field')
        return value


def iter_question_rows(path, field, *, chunk_chars=65536):
    """Yield original physical LF/CRLF row IDs; validate even ignored tails."""
    with Path(path).open('r', encoding='utf-8', newline='') as handle:
        reader, line = Reader(handle, chunk_chars), 0
        while True:
            reader.space()
            if reader.peek() == '\n':
                reader.take(); line += 1; continue
            if not reader.peek():
                return
            if reader.peek() != '{':
                raise ValueError('reference JSONL row must be an object')
            identifier = str(line)
            value = reader.object(0, field)
            reader.space()
            ending = reader.take()
            if ending not in ('', '\n'):
                raise ValueError('extra tokens after reference JSONL object')
            line += bool(ending)
            yield identifier, {field: value}
