"""Settings, redaction, reasoning traces, file helpers and the chat client."""

from __future__ import annotations

import logging
import os
import time
from random import Random

import httpx
import pytest

from artifish.config import EndpointSettings, is_loopback, load_settings
from artifish.deps import require
from artifish.errors import ConfigError, DataError, EndpointError, MissingDependencyError
from artifish.fsio import apply_default_modes, atomic_write_text, read_jsonl, write_jsonl
from artifish.llm import ChatClient
from artifish.reasoning import ReasoningFilter, split_reasoning
from artifish.redact import MASK, RedactingFormatter, is_secret_key, redact, redact_mapping
from fakes.openai_server import FakeOpenAI


def client(server: FakeOpenAI, **kw) -> ChatClient:
    return ChatClient(EndpointSettings(base_url=server.base_url, **kw), backoff_s=0)


# --- settings ---------------------------------------------------------------


def test_defaults_need_no_file():
    settings = load_settings(env={})
    assert settings.chat.host == "127.0.0.1"
    assert settings.rag.top_k == 5


def test_explicit_missing_file_is_an_error(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_settings(tmp_path / "nope.yaml", env={})


def test_legacy_flat_keys_are_mapped(tmp_path):
    file = tmp_path / "s.yaml"
    file.write_text(
        'MODEL_ID: "org/model"\nSERPAPI_KEY: "abc123"\nCASSANDRA_CONTACT_POINTS: "a, b"\n'
        'HUGGINGFACE_TOKEN: "xxxxxxxx"\nCHROMA_DB_PATH: "/data/db"\n'
    )
    settings = load_settings(file, env={})
    assert settings.model.id == "org/model"
    assert settings.web.provider == "serpapi"
    assert settings.cassandra.hosts == ["a", "b"]
    assert settings.hub.token is None, "placeholder must not be treated as a token"
    assert str(settings.rag.chroma_path) == "/data/db"


def test_environment_overrides_file(tmp_path):
    file = tmp_path / "s.yaml"
    file.write_text("rag:\n  top_k: 3\n")
    env = {"ARTIFISH_RAG__TOP_K": "9", "ARTIFISH_CASSANDRA__HOSTS": '["x","y"]'}
    settings = load_settings(file, env=env)
    assert settings.rag.top_k == 9
    assert settings.cassandra.hosts == ["x", "y"]


@pytest.mark.parametrize("text", ["rag:\n  topk: 3\n", "nonsense: 1\n", "- a\n", "a: [\n"])
def test_bad_settings_are_reported(tmp_path, text):
    file = tmp_path / "s.yaml"
    file.write_text(text)
    with pytest.raises(ConfigError):
        load_settings(file, env={})


def test_validation_errors_do_not_echo_values(tmp_path):
    file = tmp_path / "s.yaml"
    file.write_text("chat:\n  password: [hunter2secret]\n")
    with pytest.raises(ConfigError) as caught:
        load_settings(file, env={})
    assert "hunter2secret" not in str(caught.value)


@pytest.mark.parametrize("empty", ["", "null"])
def test_optional_settings_can_be_switched_off_from_the_environment(tmp_path, empty):
    file = tmp_path / "s.yaml"
    file.write_text("chat:\n  username: ana\nrag:\n  data_dir: /data\n")
    names = ("RAG__RERANKER_MODEL", "RAG__DATA_DIR", "CHAT__USERNAME", "CHAT__PASSWORD")
    names += ("CASSANDRA__CA_CERT", "ENDPOINT__MODEL")
    settings = load_settings(file, env={f"ARTIFISH_{name}": empty for name in names})
    assert settings.rag.reranker_model is None and settings.rag.data_dir is None
    assert settings.chat.username is None and settings.chat.password is None
    assert settings.cassandra.ca_cert is None and settings.endpoint.model is None


@pytest.mark.parametrize("field", ["MODEL", "API_KEY", "BASE_URL"])
def test_an_empty_judge_setting_does_not_switch_the_judge_on(tmp_path, field):
    env = {f"ARTIFISH_JUDGE__{field}": ""}
    assert load_settings(env=env).judge is None
    file = tmp_path / "s.yaml"
    file.write_text('judge: {model: "", api_key: }\n')
    assert load_settings(file, env=env).judge is None
    if field != "BASE_URL":
        judge = load_settings(env={**env, "ARTIFISH_JUDGE__BASE_URL": "http://j/v1"}).judge
        assert (judge.base_url, judge.model, judge.api_key) == ("http://j/v1", None, None)


def test_an_unknown_judge_setting_is_an_error_even_when_empty():
    with pytest.raises(ConfigError, match=r"judge\.modle"):
        load_settings(env={"ARTIFISH_JUDGE__MODLE": ""})


def test_empty_text_in_a_file_means_unset_too(tmp_path):
    file = tmp_path / "s.yaml"
    file.write_text('rag:\n  reranker_model: ""\n  data_dir: ""\nchat:\n  password: ""\n')
    settings = load_settings(file, env={})
    assert settings.rag.reranker_model is None and settings.rag.data_dir is None
    assert settings.chat.password is None


@pytest.mark.parametrize("blank", ["", "  "])
@pytest.mark.parametrize(
    "name",
    ["model.id", "rag.embedding_model", "rag.state_dir", "chat.host", "chat.port",
     "chat.feedback_dir"],
)  # fmt: skip
def test_empty_value_for_a_required_setting_is_an_error(tmp_path, name, blank):
    section, field = name.split(".")
    file = tmp_path / "s.yaml"
    file.write_text(f'{section}:\n  {field}: "{blank}"\n')
    env = {f"ARTIFISH_{section}__{field}".upper(): blank}
    for load in (lambda: load_settings(env=env), lambda: load_settings(file, env={})):
        with pytest.raises(ConfigError, match=rf"{section}\.{field}: .*must not be empty"):
            load()


@pytest.mark.parametrize("hosts", ["", " , ", "[]"])
def test_cassandra_needs_a_host(hosts):
    with pytest.raises(ConfigError, match=r"cassandra\.hosts: .*at least 1"):
        load_settings(env={"ARTIFISH_CASSANDRA__HOSTS": hosts})


def test_the_system_prompt_may_be_empty():
    assert load_settings(env={"ARTIFISH_CHAT__SYSTEM_PROMPT": ""}).chat.system_prompt == ""


@pytest.mark.parametrize("password", ["[k3Lq9zT2vXw8", "[abcdefghijkl]", "{a: b}", "1234567890"])
def test_text_from_the_environment_is_taken_as_it_is(password):
    settings = load_settings(env={"ARTIFISH_CHAT__PASSWORD": password})
    assert settings.chat.password.get_secret_value() == password


def test_only_lists_and_mappings_are_parsed():
    replication = "{class: NetworkTopologyStrategy, dc1: 3}"
    settings = load_settings(env={"ARTIFISH_CASSANDRA__REPLICATION": replication})
    assert settings.cassandra.replication == {"class": "NetworkTopologyStrategy", "dc1": 3}
    assert load_settings(env={"ARTIFISH_CASSANDRA__HOSTS": "a, b"}).cassandra.hosts == ["a", "b"]
    with pytest.raises(ConfigError, match="ARTIFISH_CASSANDRA__HOSTS: not a valid list"):
        load_settings(env={"ARTIFISH_CASSANDRA__HOSTS": "[a"})


def test_bracketed_ipv6_address_can_be_bound():
    assert load_settings(env={"ARTIFISH_CHAT__HOST": "[::1]"}).chat.host == "::1"


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("ARTIFISH_ENDPOINT_BASE_URL", "ARTIFISH_ENDPOINT__BASE_URL"),
        ("ARTIFISH_RAG_TOPK", "ARTIFISH_RAG__TOPK"),
        ("ARTIFISH_CHAT_PORT", "ARTIFISH_CHAT__PORT"),
        ("ARTIFISH_NOWHERE__X", "nowhere"),
        ("ARTIFISH_RAG__TOPK", "rag.topk"),
    ],
)
def test_mistyped_environment_names_are_errors(name, expected):
    with pytest.raises(ConfigError, match=expected):
        load_settings(env={name: "7"})


def test_unrelated_environment_names_are_left_alone():
    # The last ones are what Kubernetes sets for a service called artifish-chat.
    env = {
        "ARTIFISH_ADAPTER_STATE": "x",
        "ARTIFISH_CONFIG": "",
        "ARTIFISH_CHAT_SERVICE_HOST": "10.0.0.1",
        "ARTIFISH_CHAT_SERVICE_PORT_HTTP": "7860",
        "ARTIFISH_CHAT_PORT": "tcp://10.0.0.1:7860",
        "ARTIFISH_CHAT_PORT_7860_TCP_ADDR": "10.0.0.1",
    }
    assert load_settings(env=env) == load_settings(env={})


def test_empty_sections_use_defaults(tmp_path):
    file = tmp_path / "s.yaml"
    file.write_text("rag:\nhub:\n")
    assert load_settings(file, env={"HF_TOKEN": "t"}).hub.token.get_secret_value() == "t"


@pytest.mark.parametrize(
    ("host", "expected"),
    [("127.0.0.1", True), ("localhost", True), ("::1", True), ("0.0.0.0", False), ("a.b", False)],
)
def test_is_loopback(host, expected):
    assert is_loopback(host) is expected


# --- redaction --------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "token hf_abcdefghijklmnop",
        "Authorization: Bearer abcdef0123456789",
        "https://user:sup3rsecret@host/x",
        "password=sup3rsecret",
        '{"api_key": "sup3rsecret"}',
        "SERPAPI_KEY_api_key: sup3rsecret",
        "db_password_prod=sup3rsecret",
        "access-token: sup3rsecret",
        "-----BEGIN RSA PRIVATE KEY-----\nsup3rsecret\n-----END RSA PRIVATE KEY-----",
        "jwt eyJhbGciOiJIUzI1.eyJzdWIiOiIxMjM0.sup3rsecret",
        "AKIAABCDEFGHIJKLMNOP",
    ],
)
def test_redact_masks_credentials(text):
    result = redact(text)
    assert MASK in result
    for secret in ("sup3rsecret", "abcdefghijklmnop", "abcdef0123456789", "AKIAABCD"):
        assert secret not in result


@pytest.mark.parametrize(
    ("text", "masked"),
    [
        ('password="my secret phrase" ok', f'password="{MASK}" ok'),
        ("password = 'it is \"my\" phrase'", f"password = '{MASK}'"),
        ('password="a \\"b\\" c" ok', f'password="{MASK}" ok'),
        (r"{\"password\": \"my secret phrase\"}", rf"{{\"password\": \"{MASK}\"}}"),
        (r"password=\"Hunter22\" ok", rf"password=\"{MASK}\" ok"),
        ('password="x" ok', f'password="{MASK}" ok'),
        ('password="my secret phra', f'password="{MASK}'),
        ('password="cut short\nnext line', f'password="{MASK}\nnext line'),
        ("User ID=svc;Pwd=Hunter22!;Db=x", f"User ID=svc;Pwd={MASK};Db=x"),
        ("Pwd={Hunter 22;x};Db=x", f"Pwd={{{MASK}}};Db=x"),
        ("Pwd={Hunter}}22;x};Db=x", f"Pwd={{{MASK}}};Db=x"),
        ("db_pwd=Zorro99x", f"db_pwd={MASK}"),
        ("dbPwd: 'Zorro 99x'", f"dbPwd: '{MASK}'"),
        ("accessToken=Zorro99x", f"accessToken={MASK}"),
        ("private_key=Zorro99x", f"private_key={MASK}"),
        ("passphrase='correct horse'", f"passphrase='{MASK}'"),
        ("PASSWORD=N'Hunter22!', CHECK_POLICY=OFF", f"PASSWORD=N'{MASK}', CHECK_POLICY=OFF"),
        ("PASSWORD = 'it''s my secret phrase' x", f"PASSWORD = '{MASK}' x"),
        ("password=b'Zorro 99x'", f"password=b'{MASK}'"),
        ("app password=&quot;my secret phrase&quot;<", f"app password=&quot;{MASK}&quot;<"),
        ("password=&#39;my secret phra</Data>", f"password=&#39;{MASK}</Data>"),
        ("password=\"it's my secret phra", f'password="{MASK}'),
        ('"user=x password=""my secret"" ok"', f'"user=x password=""{MASK}"" ok"'),
        ('password=",; secret" ok', f'password="{MASK}" ok'),
        ('config["password"] = "my secret"', f'config["password"] = "{MASK}"'),
        ('password := "my secret"', f'password := "{MASK}"'),
        ("'password' => 'my secret'", f"'password' => '{MASK}'"),
        ('password: str = "my secret"', f'password: str = "{MASK}"'),
        (r"{\"password\":Hunter22\"}", rf"{{\"password\":{MASK}\"}}"),
        ("password=kJ8(mn2P", f"password={MASK}"),
        ("token: Zorro99x", f"token: {MASK}"),
        ("pwd: Zorro99x", f"pwd: {MASK}"),
        ("Your new password:\n\nZorro99x!\n", f"Your new password:\n\n{MASK}\n"),
        ("Basic dXNlcjpwYXNz", f"Basic {MASK}"),
        ("http://ops:x@hunter2pw@h:80/v1", f"http://ops:{MASK}@h:80/v1"),
        ("http://:hunter2pw@h:80/v1", f"http://:{MASK}@h:80/v1"),
        ("http://hunter2pw@h:80/v1", f"http://{MASK}@h:80/v1"),
        ("https://hunter2pw:@h/v1", f"https://{MASK}:@h/v1"),
        ("http://jo@corp.test:hunter2pw@h/v1", f"http://jo@corp.test:{MASK}@h/v1"),
        ("http://token:hunter2pw@h:80/v1", f"http://token:{MASK}@h:80/v1"),
        ("redis://:hunter2pw@h/0", f"redis://:{MASK}@h/0"),
        # Not escaped as they should be, which logs of failed connections show
        ("postgresql://svc:Winter#2024@db1/app", f"postgresql://svc:{MASK}@db1/app"),
        ("postgresql://svc:Winter?2024@db1/app", f"postgresql://svc:{MASK}@db1/app"),
        ("https://bob:Welcome#1@h/x", f"https://bob:{MASK}@h/x"),
        ("postgresql://svc:Wi'nter2024@db1/app", f"postgresql://svc:{MASK}@db1/app"),
    ],
)
def test_redact_masks_the_whole_value(text, masked):
    assert redact(text) == masked
    assert redact(masked) == masked


#: Code, prose and logs that only talk about secrets.
ORDINARY = r"""
sudo: jo : TTY=pts/0 ; PWD=/home/jo ; USER=root ; COMMAND=/bin/ls
PWD="/home/jo" OLDPWD=~/src
cd $(dirname "$0"); PWD=$(pwd) ; export PWD
pwd = os.getcwd()
PWD= USER=root
pwd=\\srv\share
pwd: prints the working directory
prompts = ["Username:", "Password:", "OK"]
pw = getpass.getpass("Password:").strip() or input('Password: ')
He typed "password:" and then "exit".
password='' or user=x
password="" user="" token=""
max_new_tokens: 2048
used 512 tokens
monkey=banana
secretary: Linda
Invalid password : local database
Failed password for root from 10.0.0.1 port 22 ssh2
SyntaxError: Unexpected token: identifier
Basic authentication failed
Basic end-to-end usage of basic authentication.
Basic JavaScript and bearer authentication
[{'name': 'login', 'parameters': {'properties': {'password': {'type': 'string'}, 'token': {}}}}]
password: { type: String, required: true }
def login(user: str, password: Optional[str] = None, token: string) -> None:
    self.password = password
    connect(user=user, password=password, token=self.token, db_password=db_password)
    token = b64encode(pair).decode() if token == 0x00: `token=False`
    password = secrets.token_hex(16)
    token = os.environ["HF_TOKEN"]
    token = tokenizer.decode(ids)
    if password == expected or token == other:
    url = f"https://h/?token={token}&password={self.password!r}"
    url = "https://h/?token=" + token
const token = await get_token()
printf("password: %s\n", pw)
psql password=$DB_PASSWORD
export PGPASSWORD="${DB_PASSWORD}"
password: "{{ vault_password }}"
curl -H "Authorization: Bearer $TOKEN" https://h/v1
secret:
  name: web
  key: tls
DB_PASSWORD=
DB_PORT=5432
Enter your password:
Then press enter
<label>Password:</label><input type="password" name="password" value="">
from huggingface_hub import hf_hub_download, hf_transfer
class="sk-estimator-doc-link"
git clone git@h.test:x/y.git https://h.test/a@b
http://h.test:80?u=jo@corp.test http://h.test:80#a@b http://h.test/x:y?z=a@b
if token == "+" or token == ")" or token == 'EOF' or token == "keyword":
url=https://h.test:8443;user=jo@corp.test http://h.test:80,jo@corp.test
""".strip()


@pytest.mark.parametrize("text", [*ORDINARY.splitlines(), ORDINARY])
def test_redact_leaves_ordinary_text(text):
    assert redact(text) == text


def test_redacting_twice_changes_nothing_more():
    """The leak check of the data commands relies on it."""
    parts = [
        *("password", "Password:", "pwd", "PWD=", "Pwd={", "token", "accessToken", "api_key"),
        *("Authorization: ", "Bearer ", "Basic ", "hf_abcdefghij12", "sk-abc123def456"),
        *("-----BEGIN PRIVATE KEY-----", "http://", "redis://", "user", "a", "x1y2z3w4", "str"),
        *("os.environ", "self.", "${", "{{", "}}", "$(", "%s", "=", "==", "=>", ":", "'", '"'),
        *("''", '""', "\\", '\\"', "&quot;", "&", "@", "/", "?", "(", ")", "[", "]", "{", "}"),
        *("<", ">", ",", ";", ".", "+", "-", "_", "$", "%", "`", " ", " ", " ", "\n", MASK),
    ]
    random = Random(0)
    for _ in range(20_000):
        text = "".join(random.choices(parts, k=random.randint(2, 12)))
        once = redact(text)
        assert redact(once) == once, text


def test_redaction_is_linear_on_long_unbroken_text():
    started = time.perf_counter()
    for filler in (
        "a",
        "a-",
        "password",
        "Bearer ",
        "-----BEGIN PRIVATE KEY-----",
        'password="',
        "pwd={",
        "pwd=${",
        "password==",
        "password=$a",
        'password:") ',
        "password:\n",
        "http://a@",
        "\\",
    ):
        redact(filler * (200_000 // len(filler)))
    assert time.perf_counter() - started < 5


@pytest.mark.parametrize("name", ["api-key", "accessToken", "HF_TOKEN", "clientSecret", "auth"])
def test_secret_key_names(name):
    assert is_secret_key(name)


@pytest.mark.parametrize("name", ["max_new_tokens", "tokens", "author", "path"])
def test_ordinary_key_names(name):
    assert not is_secret_key(name)


def test_redact_mapping_masks_by_key():
    value = {"a": {"password": "p", "tokens": 5}, "list": ["hf_abcdefghijkl"]}
    assert redact_mapping(value) == {"a": {"password": MASK, "tokens": 5}, "list": [MASK]}


def test_log_tracebacks_are_redacted():
    try:
        raise RuntimeError("password=sup3rsecret")
    except RuntimeError:
        import sys

        record = logging.LogRecord("x", 40, "f", 1, "boom", (), sys.exc_info())
    assert "sup3rsecret" not in RedactingFormatter().format(record)


# --- reasoning --------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("<think>a</think>b", ("a", "b")),
        ("a</think>b", ("a", "b")),
        ("b", ("", "b")),
        ("<think>never closed", ("never closed", "")),
        ("<think>a</think>b<think>c</think>d", ("a\nc", "bd")),
    ],
)
def test_split_reasoning(text, expected):
    assert split_reasoning(text) == expected


@pytest.mark.parametrize("size", [1, 2, 3, 7, 100])
def test_stream_filter_handles_split_tags(size):
    text = "x <think>secret</think>visible <b>"
    stream = ReasoningFilter()
    seen = "".join(stream.feed(text[i : i + size]) for i in range(0, len(text), size))
    assert seen + stream.flush() == "x visible <b>"
    assert stream.reasoning == "secret"


def test_primed_stream_filter_starts_inside():
    stream = ReasoningFilter(primed=True)
    assert stream.feed("secret</thi") + stream.feed("nk>ok") + stream.flush() == "ok"


# --- files and extras -------------------------------------------------------


def test_jsonl_round_trip_and_errors(tmp_path):
    path = tmp_path / "a" / "x.jsonl"
    assert write_jsonl(path, [{"a": "é"}, {"b": 2}]) == 2
    assert list(read_jsonl(path)) == [{"a": "é"}, {"b": 2}]
    path.write_text('{"a": 1}\n[1]\n')
    with pytest.raises(DataError, match=r"x\.jsonl:2"):
        list(read_jsonl(path))


def test_jsonl_in_another_encoding_is_refused(tmp_path):
    path = tmp_path / "x.jsonl"
    path.write_bytes('{"a": "é"}'.encode("cp1252"))
    with pytest.raises(DataError, match=r"x\.jsonl: not UTF-8.*iconv"):
        list(read_jsonl(path))


def test_default_modes_let_a_service_user_read_the_files(tmp_path):
    (tmp_path / "sub").mkdir()
    files = [tmp_path / "a", tmp_path / "sub" / "b"]
    for file in files:
        file.touch(mode=0o600)
    before = os.umask(0o027)
    try:
        apply_default_modes(tmp_path)
    finally:
        os.umask(before)
    assert [file.stat().st_mode & 0o777 for file in files] == [0o640, 0o640]


def test_failed_atomic_write_keeps_the_original(tmp_path):
    path = tmp_path / "f"
    path.write_text("old")
    with pytest.raises(TypeError):
        atomic_write_text(path, 5)  # type: ignore[arg-type]
    assert path.read_text() == "old"
    assert list(tmp_path.iterdir()) == [path]


def test_require_names_the_extra():
    with pytest.raises(MissingDependencyError, match=r"artifish\[rag\]"):
        require("definitely_not_a_module", extra="rag")


# --- chat client ------------------------------------------------------------


def test_chat_strips_reasoning_and_reports_usage(server):
    server.reply = "plan</think>answer"
    with client(server) as llm:
        result = llm.chat([{"role": "user", "content": "q"}], max_tokens=9)
    assert (result.content, result.reasoning, result.finish_reason) == ("answer", "plan", "stop")
    assert server.bodies()[0]["max_tokens"] == 9
    assert server.bodies()[0]["model"] == "base-model"


def test_stream_hides_reasoning(server):
    server.reply = "<think>plan</think>the answer"
    with client(server) as llm:
        stream = llm.stream([{"role": "user", "content": "q"}])
        assert "".join(stream) == "the answer"
    assert stream.reasoning == "plan"
    assert stream.finish_reason == "stop"
    assert stream.ttft_s is not None
    assert stream.prompt_tokens == 7


def test_native_reasoning_field_is_used(server):
    server.reply = {"content": "a", "reasoning": "r"}
    with client(server) as llm:
        assert llm.chat([]).reasoning == "r"
        stream = llm.stream([])
        assert list(stream) == ["a"]
        assert stream.reasoning == "r"


def test_retries_then_succeeds(server):
    server.failures = [(503, {"error": "busy"}), (429, {"error": "slow down"})]
    with client(server) as llm:
        assert llm.chat([]).content == "ok"
    assert len(server.bodies()) == 3


def test_client_errors_are_relayed_not_retried(server):
    server.failures = [(400, {"error": {"message": "context too long api_key=sup3rsecret"}})]
    with client(server) as llm, pytest.raises(EndpointError, match="context too long") as caught:
        llm.chat([])
    assert caught.value.status == 400
    assert "sup3rsecret" not in str(caught.value)
    assert len(server.bodies()) == 1


def test_cut_stream_is_an_error(server):
    server.truncate_stream = True
    with client(server) as llm, pytest.raises(EndpointError, match="ended before"):
        list(llm.stream([]))


@pytest.mark.parametrize("reason", ["abort", "error"])
def test_an_answer_the_server_gave_up_on_is_an_error(server, reason):
    server.reply = {"content": "Let me", "finish_reason": reason}
    with client(server) as llm:
        with pytest.raises(EndpointError, match="stopped before"):
            llm.chat([])
        stream = llm.stream([])
        with pytest.raises(EndpointError, match="stopped before"):
            list(stream)
        assert stream.finish_reason == reason


def test_ambiguous_model_must_be_chosen(server):
    server.models = ["a", "b"]
    with client(server) as llm, pytest.raises(EndpointError, match=r"endpoint\.model"):
        llm.chat([])


def test_errors_do_not_show_the_password_in_the_url(server):
    url = server.base_url.replace("://", "://user:hunter22pass@")
    settings = EndpointSettings(base_url=url, max_retries=0)
    server.models = ["a", "b"]
    server.failures = [(400, {"error": "bad request"})]
    messages = []
    with ChatClient(settings) as llm:
        for call in (lambda: llm.model, lambda: llm.chat([], model="a")):
            with pytest.raises(EndpointError) as caught:
                call()
            messages.append(str(caught.value))
    reply = httpx.MockTransport(lambda _: httpx.Response(200, json={"data": None}))
    with ChatClient(settings, transport=reply) as llm, pytest.raises(EndpointError) as caught:
        llm.models()
    messages.append(str(caught.value))
    for message in messages:
        assert "127.0.0.1" in message
        assert "hunter22pass" not in message


def test_unreachable_server():
    settings = EndpointSettings(base_url="http://127.0.0.1:9/v1", max_retries=0)
    with ChatClient(settings) as llm, pytest.raises(EndpointError, match="cannot reach"):
        llm.models()


def test_redact_still_masks_a_real_token_in_a_comparison():
    assert redact('if token == "abcd1234efgh":') == f'if token == "{MASK}":'
