from __future__ import annotations

import json
import tempfile
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app.api.app_config import build_runtime_config
from app.api.auth_deps import SESSION_COOKIE_NAME
from app.api.fastapi_app import create_app
from app.api.routes.auth_routes import _reset_login_limits
from app.services.auth_service import AuthService
from app.services.chat_attachment_service import ChatAttachmentNotFound, ChatAttachmentService
from app.services.personal_kb_service import PersonalKbService
from app.services.session_store import SessionStore
from tests.test_rag_regressions import FastApiArchitectureRefactorTests


def _build_auth_test_app(temp_dir: str):
    args = FastApiArchitectureRefactorTests._build_args(
        auth_enabled=True,
        auth_invite_code="LAB-2026",
    )
    base_cfg = build_runtime_config(args)
    data_dir = Path(temp_dir)
    cfg = replace(
        base_cfg,
        data_dir=data_dir,
        local_corpus_dir=data_dir / "local_corpus",
        session_store_path=str(data_dir / "sessions" / "sessions.db"),
        auth_enabled=True,
        auth_invite_code="LAB-2026",
    )
    fake_model = MagicMock()
    fake_model.hierarchical_retriever.get_index_counts.return_value = {"element": 0}
    with (
        patch("os.path.isdir", return_value=True),
        patch("urllib.request.urlopen"),
        patch("app.api.fastapi_app.RagBootstrap.create_runtime", return_value=fake_model),
    ):
        app = create_app(cfg)
    ctx = app.state.context
    ctx.model = fake_model
    ctx.kb_service.overview = MagicMock(return_value={"documents": 0})
    ctx.embedding_service.bootstrap_local_corpus = MagicMock()
    ctx.session_store = SessionStore(cfg.session_store_path)
    ctx.sessions = ctx.session_store.create_cache(max_entries=32)
    ctx.personal_kb_service = PersonalKbService(data_dir / "personal_kb")
    ctx.chat_attachment_service = ChatAttachmentService(data_dir / "chat_uploads")
    ctx.auth_service = AuthService(data_dir / "auth" / "users.db", default_invite_code="LAB-2026")
    return app


def test_multiuser_setup_register_isolation_and_permissions() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        app = _build_auth_test_app(temp_dir)
        ctx = app.state.context
        # Pre-seed an unowned legacy session and personal note before admin setup.
        legacy_sid = "00000000-0000-0000-0000-000000000001"
        ctx.session_store.create_session(ctx.sessions, legacy_sid)
        ctx.session_store.store_chat_turn(ctx.sessions, legacy_sid, "旧问题", "旧回答")
        legacy_note = ctx.personal_kb_service.create_note(
            None, title="历史笔记", content="单机时期笔记内容"
        )

        with (
            patch("os.path.isdir", return_value=True),
            patch("urllib.request.urlopen"),
            patch("app.api.fastapi_app.RagBootstrap.create_runtime", return_value=ctx.model),
        ):
            admin_client = TestClient(app)
            stu_a = TestClient(app)
            stu_b = TestClient(app)
            anon = TestClient(app)

            # 1. Anonymous requests are blocked except /api/health and /api/auth/status
            assert anon.get("/api/health").status_code == 200
            st = anon.get("/api/auth/status").json()
            assert st["auth_enabled"] is True
            assert st["needs_setup"] is True
            assert anon.get("/api/sessions").status_code == 401
            assert anon.get("/api/kb/documents").status_code == 401

            # 2. First-run admin setup claims legacy data
            setup_res = admin_client.post(
                "/api/auth/setup",
                json={"username": "pi_admin", "password": "secret123", "display_name": "导师"},
            )
            assert setup_res.status_code == 200
            assert setup_res.json()["user"]["role"] == "admin"
            admin_sessions = admin_client.get("/api/sessions").json()["sessions"]
            assert any(item["id"] == legacy_sid for item in admin_sessions)
            admin_notes = admin_client.get("/api/personal-kb/documents").json()["items"]
            assert any(item["doc_id"] == legacy_note["doc_id"] for item in admin_notes)

            # 3. Student registration checks invite code
            bad_reg = stu_a.post(
                "/api/auth/register",
                json={"username": "alice", "password": "password1", "invite_code": "WRONG"},
            )
            assert bad_reg.status_code == 403

            reg_a = stu_a.post(
                "/api/auth/register",
                json={
                    "username": "alice",
                    "password": "password1",
                    "invite_code": "LAB-2026",
                    "display_name": "Alice",
                },
            )
            assert reg_a.status_code == 200
            assert reg_a.json()["user"]["role"] == "member"

            reg_b = stu_b.post(
                "/api/auth/register",
                json={
                    "username": "bob",
                    "password": "password2",
                    "invite_code": "LAB-2026",
                    "display_name": "Bob",
                },
            )
            assert reg_b.status_code == 200

            # 4. Session isolation between Alice and Bob
            sid_a = stu_a.post("/api/sessions").json()["id"]
            sid_b = stu_b.post("/api/sessions").json()["id"]
            alice_list = [s["id"] for s in stu_a.get("/api/sessions").json()["sessions"]]
            assert sid_a in alice_list
            assert sid_b not in alice_list
            assert legacy_sid not in alice_list
            assert stu_b.get(f"/api/sessions/{sid_a}").status_code == 404
            assert stu_b.delete(f"/api/sessions/{sid_a}").status_code == 404
            assert stu_b.get(f"/api/sessions/{sid_a}/export?format=md").status_code == 404

            # Clear-all only clears Alice's own sessions, leaving Bob's untouched
            assert stu_a.delete("/api/sessions").status_code == 200
            assert stu_a.get("/api/sessions").json()["sessions"] == []
            assert [s["id"] for s in stu_b.get("/api/sessions").json()["sessions"]] == [sid_b]

            # 5. Personal KB isolation between Alice and Bob
            note_a = stu_a.post(
                "/api/personal-kb/notes",
                json={"title": "Alice秘密笔记", "content": "量子纠错实验记录ALPHA-77"},
            ).json()["document"]
            assert stu_b.get("/api/personal-kb/documents").json()["total"] == 0
            assert stu_b.get(f"/api/personal-kb/documents/{note_a['doc_id']}").status_code == 404
            assert (
                stu_b.post("/api/personal-kb/search", json={"query": "ALPHA-77"}).json()["hits"]
                == []
            )
            assert len(stu_a.post("/api/personal-kb/search", json={"query": "ALPHA-77"}).json()["hits"]) == 1

            # 6. Role permissions: member can read shared KB, cannot delete KB / change LLM / manage users
            assert stu_a.get("/api/kb/overview").status_code == 200
            assert stu_a.delete("/api/kb/documents/nonexistent").status_code == 403
            assert stu_a.post("/api/kb/repair-index").status_code == 403
            assert stu_a.get("/api/system/llm").status_code == 403
            assert stu_a.get("/api/auth/users").status_code == 403

            # Admin can access LLM settings & member list
            assert admin_client.get("/api/system/llm").status_code == 200
            users_payload = admin_client.get("/api/auth/users").json()
            assert len(users_payload["users"]) == 3
            assert users_payload["invite_code"] == "LAB-2026"


def _mcp_call(client: TestClient, tool: str, arguments: dict | None = None) -> dict:
    response = client.post(
        "/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": tool, "arguments": arguments or {}},
        },
    )
    return {"status": response.status_code, "body": response.json()}


def test_mcp_requires_login_and_scopes_personal_kb() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        _reset_login_limits()
        app = _build_auth_test_app(temp_dir)
        with (
            patch("os.path.isdir", return_value=True),
            patch("urllib.request.urlopen"),
            patch("app.api.fastapi_app.RagBootstrap.create_runtime", return_value=app.state.context.model),
        ):
            admin = TestClient(app)
            alice = TestClient(app)
            bob = TestClient(app)
            anon = TestClient(app)

            admin.post("/api/auth/setup", json={"username": "pi_admin", "password": "secret123"})
            alice.post(
                "/api/auth/register",
                json={"username": "alice", "password": "password1", "invite_code": "LAB-2026"},
            )
            bob.post(
                "/api/auth/register",
                json={"username": "bob", "password": "password2", "invite_code": "LAB-2026"},
            )

            alice_note = alice.post(
                "/api/personal-kb/notes",
                json={"title": "Alice秘密笔记", "content": "量子纠错实验ALPHA-77"},
            ).json()["document"]
            bob.post(
                "/api/personal-kb/notes",
                json={"title": "Bob秘密笔记", "content": "钙钛矿配方BETA-91"},
            )

            # 1. 未登录一律拒绝，个人库不再对匿名 MCP 开放
            assert anon.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"}).status_code == 401
            assert anon.get("/mcp/info").status_code == 401

            # 2. 登录后 MCP 只能看到自己的文档与检索命中
            listing = _mcp_call(alice, "list_personal_docs")
            assert listing["status"] == 200
            listing_text = listing["body"]["result"]["content"][0]["text"]
            assert "ALPHA-77" in listing_text
            assert "BETA-91" not in listing_text

            hit = _mcp_call(alice, "search_personal_kb", {"query": "BETA-91"})
            hit_payload = json.loads(hit["body"]["result"]["content"][0]["text"])
            assert hit_payload["count"] == 0

            # 3. MCP 写入落在当前登录用户名下，别人看不到
            created = _mcp_call(
                alice, "create_personal_note", {"title": "MCP笔记", "content": "MCP写入内容GAMMA-5"}
            )
            assert created["status"] == 200
            created_id = json.loads(created["body"]["result"]["content"][0]["text"])["document"]["doc_id"]
            assert alice.get(f"/api/personal-kb/documents/{created_id}").status_code == 200
            assert bob.get(f"/api/personal-kb/documents/{created_id}").status_code == 404
            assert bob.get(f"/api/personal-kb/documents/{alice_note['doc_id']}").status_code == 404


def test_login_rate_limit_blocks_repeated_failures() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        _reset_login_limits()
        app = _build_auth_test_app(temp_dir)
        with (
            patch("os.path.isdir", return_value=True),
            patch("urllib.request.urlopen"),
            patch("app.api.fastapi_app.RagBootstrap.create_runtime", return_value=app.state.context.model),
        ):
            client = TestClient(app)
            client.post("/api/auth/setup", json={"username": "pi_admin", "password": "secret123"})

            for _ in range(5):
                bad = client.post("/api/auth/login", json={"username": "ghost", "password": "wrong-pass"})
                assert bad.status_code == 401
            blocked = client.post("/api/auth/login", json={"username": "ghost", "password": "wrong-pass"})
            assert blocked.status_code == 429
            assert "Retry-After" in blocked.headers

            # 正常账号不受别的用户名锁定影响，且成功登录会清掉自己的失败计数
            assert client.post(
                "/api/auth/login", json={"username": "pi_admin", "password": "secret123"}
            ).status_code == 200
            _reset_login_limits()


def test_delete_user_cascades_sessions_notes_and_attachments() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        _reset_login_limits()
        app = _build_auth_test_app(temp_dir)
        ctx = app.state.context
        with (
            patch("os.path.isdir", return_value=True),
            patch("urllib.request.urlopen"),
            patch("app.api.fastapi_app.RagBootstrap.create_runtime", return_value=ctx.model),
        ):
            admin = TestClient(app)
            bob = TestClient(app)
            admin.post("/api/auth/setup", json={"username": "pi_admin", "password": "secret123"})
            reg = bob.post(
                "/api/auth/register",
                json={"username": "bob", "password": "password2", "invite_code": "LAB-2026"},
            )
            bob_id = reg.json()["user"]["user_id"]

            sid = bob.post("/api/sessions").json()["id"]
            note = bob.post(
                "/api/personal-kb/notes", json={"title": "Bob笔记", "content": "即将被级联清理"}
            ).json()["document"]
            attachment = ctx.chat_attachment_service.create_from_bytes(
                "tmp.txt", b"hello cascade", owner_id=bob_id
            )
            assert ctx.session_store.get_session_row(sid) is not None
            assert ctx.personal_kb_service.list_documents(user_id=bob_id)["total"] == 1

            assert admin.delete(f"/api/auth/users/{bob_id}").status_code == 200

            assert ctx.session_store.get_session_row(sid) is None
            assert ctx.personal_kb_service.list_documents(user_id=bob_id)["total"] == 0
            try:
                ctx.personal_kb_service.get_document(note["doc_id"], user_id=bob_id)
            except KeyError:
                pass
            else:
                raise AssertionError("删除账号后个人库文档仍在")
            try:
                ctx.chat_attachment_service.get_public_info(
                    attachment["id"], owner_id=bob_id
                )
            except ChatAttachmentNotFound:
                pass
            else:
                raise AssertionError("删除账号后附件仍在")
            # 旧 token 立即失效，会话接口回到 401
            assert bob.get("/api/sessions").status_code == 401


def test_legacy_attachments_are_claimed_not_shared() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        _reset_login_limits()
        app = _build_auth_test_app(temp_dir)
        ctx = app.state.context
        with (
            patch("os.path.isdir", return_value=True),
            patch("urllib.request.urlopen"),
            patch("app.api.fastapi_app.RagBootstrap.create_runtime", return_value=ctx.model),
        ):
            # 认证开启前上传的遗留附件，owner_id 为空
            legacy = ctx.chat_attachment_service.create_from_bytes(
                "legacy.txt", b"legacy attachment body", owner_id=""
            )

            admin = TestClient(app)
            admin.post("/api/auth/setup", json={"username": "pi_admin", "password": "secret123"})
            reg = TestClient(app)
            reg.post(
                "/api/auth/register",
                json={"username": "bob", "password": "password2", "invite_code": "LAB-2026"},
            )
            admin_id = admin.get("/api/auth/status").json()["user"]["user_id"]
            bob_id = reg.get("/api/auth/status").json()["user"]["user_id"]

            # 认领后归属首位管理员，不再对其他成员可见
            try:
                ctx.chat_attachment_service.get_public_info(legacy["id"], owner_id=bob_id)
            except ChatAttachmentNotFound:
                pass
            else:
                raise AssertionError("遗留附件仍被其他成员读取")
            claimed = ctx.chat_attachment_service.get_public_info(
                legacy["id"], owner_id=admin_id
            )
            assert claimed["filename"] == "legacy.txt"


def test_upload_jobs_are_scoped_to_owner() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        _reset_login_limits()
        app = _build_auth_test_app(temp_dir)
        with (
            patch("os.path.isdir", return_value=True),
            patch("urllib.request.urlopen"),
            patch("app.api.fastapi_app.RagBootstrap.create_runtime", return_value=app.state.context.model),
        ):
            alice = TestClient(app)
            bob = TestClient(app)
            alice.post("/api/auth/setup", json={"username": "pi_admin", "password": "secret123"})
            bob.post(
                "/api/auth/register",
                json={"username": "bob", "password": "password2", "invite_code": "LAB-2026"},
            )

            started = alice.post(
                "/api/upload/async",
                files={"files": ("alice-note.txt", b"uploaded by alice", "text/plain")},
            )
            assert started.status_code == 200
            job_id = started.json()["job_id"]

            # 归属人可轮询到任务，他人一律视为不存在
            mine = alice.get(f"/api/upload/jobs/{job_id}")
            assert mine.status_code == 200
            assert mine.json()["total"] == 1
            assert bob.get(f"/api/upload/jobs/{job_id}").status_code == 404


def test_change_password_revokes_existing_tokens() -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        _reset_login_limits()
        app = _build_auth_test_app(temp_dir)
        with (
            patch("os.path.isdir", return_value=True),
            patch("urllib.request.urlopen"),
            patch("app.api.fastapi_app.RagBootstrap.create_runtime", return_value=app.state.context.model),
        ):
            admin = TestClient(app)
            admin.post("/api/auth/setup", json={"username": "pi_admin", "password": "secret123"})
            old_token = admin.cookies.get(SESSION_COOKIE_NAME)
            assert old_token

            changed = admin.post(
                "/api/auth/change-password",
                json={"old_password": "secret123", "new_password": "secret456"},
            )
            assert changed.status_code == 200

            # 当前浏览器凭换发的新 token 保持登录；改密前的旧 token 立即失效
            assert admin.get("/api/sessions").status_code == 200
            old_session = TestClient(app)
            old_session.cookies.set(SESSION_COOKIE_NAME, old_token)
            assert old_session.get("/api/sessions").status_code == 401

            # 新密码可正常登录，旧密码被拒绝
            relogin = TestClient(app)
            assert relogin.post(
                "/api/auth/login",
                json={"username": "pi_admin", "password": "secret123"},
            ).status_code == 401
            relogin_ok = relogin.post(
                "/api/auth/login",
                json={"username": "pi_admin", "password": "secret456"},
            )
            assert relogin_ok.status_code == 200
            assert relogin.get("/api/sessions").status_code == 200
