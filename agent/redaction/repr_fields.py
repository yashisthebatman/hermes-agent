"""Python ``repr`` mapping-field credentials.

``repr`` uses single-quoted mapping fields, so opaque credentials in tracebacks
and pytest failure introspection bypass the double-quoted JSON rule in
``agent/redact.py``: ``{'BRAVE_API_KEY': 'opaque-value'}``. Identifier-shaped
keys are captured here, then the canonical high-confidence key policy decides
whether the value masks. Moved out of ``agent/redact.py`` when that file hit
its 2,000-line code-health cap; the policy and the pass move together so the
two cannot drift.
"""

import re

# Python ``repr`` uses single-quoted mapping fields, so opaque credentials in
# tracebacks and pytest failure introspection bypass the double-quoted JSON rule
# above: ``{'BRAVE_API_KEY': 'opaque-value'}``. Capture identifier-shaped keys
# here, then apply the canonical high-confidence key policy in the callback.
_PYTHON_REPR_SECRET_KEYS = frozenset({
    "access_token",
    "refresh_token",
    "id_token",
    "auth_token",
    "token",
    "api_key",
    "apikey",
    "client_secret",
    "secret",
    "password",
    "passwd",
    "private_key",
    "credential",
    "credentials",
    "authorization",
    "bearer",
    "secret_value",
    "raw_secret",
    "secret_input",
    "key_material",
})
_PYTHON_REPR_ENV_SUFFIXES = (
    "_API_KEY",
    "_TOKEN",
    "_SECRET",
    "_PASSWORD",
    "_PASSWD",
    "_CREDENTIAL",
    "_CREDENTIALS",
)
# Casefolded credential suffixes for mixed/camel-case key names
# (``UserPassword``, ``sessionToken``, ``clientApiKey``). Suffix-only so
# ``token_count`` / ``password_policy`` metadata keys never match. Widened per
# OpenHands/software-agent-sdk#4508.
_PYTHON_REPR_CREDENTIAL_SUFFIXES = (
    "apikey",
    "api_key",
    "token",
    "secret",
    "password",
    "passwd",
    "credential",
    "credentials", "bearer",  # ``x_bearer`` / ``authBearer``: the exact key ``bearer`` alone was listed
)
# Possessive value loops avoid storing a backtracking frame per character on
# large repr payloads (e.g. inline base64 audio); the two branches are disjoint
# and cannot match the closing quote.
_PYTHON_REPR_FIELD_RE = re.compile(
    r"'(?P<key>[A-Za-z_][A-Za-z0-9_]*)'(?P<sep>\s*:\s*)"
    r"(?:"
    r"(?P<single_prefix>[bB]?)'(?P<single_value>(?:\\.|[^'\\])++)'"
    r"|(?P<double_prefix>[bB]?)\"(?P<double_value>(?:\\.|[^\"\\])++)\""
    r")"
)
# Programmatic env lookups (``os.getenv(...)``, ``process.env.X``, ``$ENV{X}``)
# as the VALUE of a KEY=... match name a variable; they are not a leaked secret.
_ENV_LOOKUP_VALUE_RE = re.compile(r"^(?:os\.(?:getenv|environ)|process\.env|\$ENV\{)")
# Scheme-only Authorization literals (``'token '``, ``'token %s'``) hold no
# credential bytes — masking them persists broken code into compaction (#180445).
_AUTH_SCHEME_ONLY_VALUE_RE = re.compile(
    r"(?:bearer|token|basic|digest|negotiate)\s*(?:%s|%\([^)]+\)s|\{[^{}]*\})?\s*", re.IGNORECASE)


def _is_python_repr_secret_key(key: str) -> bool:
    """True for an exact secret key, however its words are joined (``secretValue``), or a credential-suffixed name."""
    folded = key.casefold()
    if folded in _PYTHON_REPR_SECRET_KEYS:
        return True
    if key.isupper() and key.endswith(_PYTHON_REPR_ENV_SUFFIXES):
        return True
    # Mixed/camel-case keys ending in a credential word (``UserPassword``,
    # ``sessionToken``, ``clientApiKey``) — the exact-set and uppercase-suffix
    # rules above miss these. Suffix-only matching keeps metadata names like
    # ``TOKEN_COUNT`` / ``PASSWORD_POLICY`` / ``SECRET_NAME`` untouched.
    # Class widened per OpenHands/software-agent-sdk#4508 (their dict-entry
    # redaction was uppercase-only and leaked mixed-case keys).
    if folded.endswith(_PYTHON_REPR_CREDENTIAL_SUFFIXES):
        return True
    # Names ending in ``key`` where a qualifier says which kind of key it is:
    # ``aws_secret_access_key``, ``SECRET_KEY``, ``privateKey``, ``signing_key``,
    # ``encryption_key``, ``master_key``, ``hmac_key``. A bare ``key``, ``public_key``,
    # ``hotkey`` and ``key_id`` stay untouched — they name cache keys, limits and ids.
    return "_".join(_key_name_words(key)) in _PYTHON_REPR_SECRET_KEYS or _is_qualified_key_name(key)


# A qualified key masks short values too, except a sample or switch that cannot be the
# credential: ``{"encryptKey": "true"}``, ``master_key: default``, ``"<your key>"``. Only a
# word-shaped bracket is a docs sample; ``<hunter2>`` / ``<Abc9!xyz>`` are still masked.
_CONFIG_PLACEHOLDER_VALUE_RE = re.compile(
    r"<[a-z]+(?:[ _-][a-z]+)+>|<(?:key|token|secret|password|value)>|true|false|yes|no|null|none|default",
    re.IGNORECASE)
_KEY_SECRET_QUALIFIERS = frozenset({
    "secret", "private", "signing", "encryption", "encrypt", "master", "hmac",
    "symmetric", "access",
})


def _key_name_words(key: str) -> list[str]:
    """Split a field name into lower-case words: ``aws_secret_access_key`` and
    ``awsSecretAccessKey`` both give ``[aws, secret, access, key]``."""
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", key)
    return [w for w in re.split(r"[^A-Za-z0-9]+", spaced.lower()) if w]


def _is_qualified_key_name(key: str) -> bool:
    """True for a ``…key`` field name whose qualifier makes it a credential.

    ``access`` is in the qualifier set because AWS pairs an access-key id with the
    secret that signs with it, and the id alone still identifies an account; it is
    never a value safe to print in a chat approval card.
    """
    words = _key_name_words(key)
    if words and words[-1] != "key":  # glued: ``privatekey``, ``secret_accesskey``; a bare ``accesskey`` is an HTML attribute
        return words[-1].endswith("key") and any(
            q in words[-1] or (words[-1] == "accesskey" and q in words) for q in _KEY_SECRET_QUALIFIERS if q != "access")
    return any(w in _KEY_SECRET_QUALIFIERS for w in words[:-1])


def is_secret_field_name(key: object) -> bool:
    """True when a mapping field named ``key`` holds a credential — the repr-field policy, for callers
    that mask structured config by field instead of by text."""
    return isinstance(key, str) and _is_python_repr_secret_key(key)


def _redact_python_repr_fields(text: str) -> str:
    """Fully mask credential fields in Python mapping ``repr`` output."""
    def _sub(match: re.Match) -> str:
        key = match.group("key")
        if not _is_python_repr_secret_key(key):
            return match.group(0)

        single_value = match.group("single_value")
        if single_value is not None:
            prefix = match.group("single_prefix") or ""
            quote = "'"
            value = single_value
        else:
            prefix = match.group("double_prefix") or ""
            quote = '"'
            value = match.group("double_value")

        # Mapping repr can contain code-shaped fixture values too. Preserve
        # programmatic env lookups just like the ENV/JSON/YAML passes do.
        if _ENV_LOOKUP_VALUE_RE.match(value):
            return match.group(0)
        # A scheme-only Authorization literal (``'token ' + tok``) holds no
        # credential bytes; the secret comes from a variable at runtime.
        if key.casefold() == "authorization" and _AUTH_SCHEME_ONLY_VALUE_RE.fullmatch(value):
            return match.group(0)
        # An upstream pass (MCP probe header scrub, _mask_token) already masked this
        # value; re-masking would erase the scheme word it deliberately kept
        # (``'Authorization': 'Digest ***'`` → ``'***'``).
        if "***" in value or value.startswith("«redacted:"):
            return match.group(0)
        # Do not retain head/tail characters here: escaped repr atoms can cross
        # a slicing boundary and leave an unescaped quote behind. A full mask is
        # parseable for both str and bytes values and leaks no opaque bytes.
        return f"'{key}'{match.group('sep')}{prefix}{quote}***{quote}"

    return _PYTHON_REPR_FIELD_RE.sub(_sub, text)
