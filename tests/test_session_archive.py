import sqlite3
import threading
import uuid
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.auth_deps import get_current_user
from app.api.routes.session_routes import router as session_router
from app.services.auth_service import AuthUser
from app.services.session_store import SessionStore


def _build_session_test_client(tmp_path):
    db_path = tmp_path / "sessions.db"
    store = SessionStore(str(db_path), expiry_days=30)
    sessions = store.create_cache()
    admin = AuthUser(user_id="admin-1", username="admin", display_name="Admin", role="admin")
    student = AuthUser(user_id="stu-1", username="stu1", display_name="Student 1", role="member")
    active_user = {"current": admin}

    app = FastAPI()
    app.state.context = SimpleNamespace(
        session_store=store,
        sessions=sessions,
        session_lock=threading.RLock(),
        corpus_service=None,
    )
    app.dependency_overrides[get_current_user] = lambda: active_user["current"]
    app.include_router(session_router)
    return TestClient(app), store, sessions, active_user, admin, student, db_path


def test_session_store_archive_migration_persistence_and_auto_unarchive(tmp_path):
    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute("""
        CREATE TABLE sessions (
            id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL DEFAULT '',
            title TEXT NOT NULL DEFAULT '新对话',
            created_at INTEGER NOT NULL,
            updated_at INTEGER NOT NULL,
            history TEXT NOT NULL DEFAULT '[]',
            summary TEXT NOT NULL DEFAULT '',
            meta TEXT NOT NULL DEFAULT '{}'
        )
    """)
    sid = str(uuid.uuid4())
    conn.execute(
        "INSERT INTO sessions (id, user_id, title, created_at, updated_at, history, summary, meta) "
        "VALUES (?, 'u1', '旧会话', 1700000000000, 1700000000000, '[]', '', '{}')",
        (sid,),
    )
    conn.commit()
    conn.close()

    store = SessionStore(str(db_path), expiry_days=36500)
    sessions = store.create_cache()
    assert store.count_archived_sessions("u1") == 0
    assert len(store.list_session_summaries("u1", archived="false")) == 1

    assert store.set_session_archived(sessions, sid, True) is True
    assert store.count_archived_sessions("u1") == 1
    assert store.list_session_summaries("u1", archived="false") == []
    archived_items = store.list_session_summaries("u1", archived="true")
    assert len(archived_items) == 1
    assert archived_items[0]["archived"] is True

    # 重新打开数据库验证持久化
    reopened = SessionStore(str(db_path), expiry_days=36500)
    reopened_cache = reopened.create_cache()
    assert reopened.count_archived_sessions("u1") == 1
    payload = reopened.get_session_payload(reopened_cache, sid)
    assert payload["archived"] is True

    # 在已归档会话中继续对话时自动取消归档
    reopened.store_chat_turn(reopened_cache, sid, "继续追问", "这是新的回答")
    assert reopened.count_archived_sessions("u1") == 0
    assert len(reopened.list_session_summaries("u1", archived="false")) == 1


def test_session_archive_routes_and_multiuser_isolation(tmp_path):
    client, store, _sessions, active_user, admin, student, _db_path = _build_session_test_client(
        tmp_path
    )

    active_user["current"] = admin
    s1 = client.post("/api/sessions").json()["id"]
    s2 = client.post("/api/sessions").json()["id"]

    active_user["current"] = student
    s_stu = client.post("/api/sessions").json()["id"]

    # 学生不能归档管理员的会话
    res_forbidden = client.patch(
        f"/api/sessions/{s1}/archive",
        json={"archived": True},
    )
    assert res_forbidden.status_code == 404

    # 管理员归档 s1
    active_user["current"] = admin
    res_arch = client.patch(
        f"/api/sessions/{s1}/archive",
        json={"archived": True},
    )
    assert res_arch.status_code == 200
    assert res_arch.json()["archived"] is True

    active = client.get("/api/sessions?archived=false").json()
    assert [item["id"] for item in active["sessions"]] == [s2]
    assert active["archived_count"] == 1

    archived = client.get("/api/sessions?archived=true").json()
    assert [item["id"] for item in archived["sessions"]] == [s1]
    assert archived["archived_count"] == 1

    all_list = client.get("/api/sessions?archived=all").json()
    assert {item["id"] for item in all_list["sessions"]} == {s1, s2}

    # 学生批量归档时传入管理员会话 ID，仅自己的会话会被更新
    active_user["current"] = student
    batch_res = client.post(
        "/api/sessions/batch-archive",
        json={"session_ids": [s2, s_stu], "archived": True},
    )
    assert batch_res.status_code == 200
    assert batch_res.json()["updated_ids"] == [s_stu]
    assert store.count_archived_sessions(admin.user_id) == 1
    assert store.count_archived_sessions(student.user_id) == 1

    # 管理员批量取消归档 s1
    active_user["current"] = admin
    unarch = client.post(
        "/api/sessions/batch-archive",
        json={"session_ids": [s1], "archived": False},
    )
    assert unarch.status_code == 200
    assert unarch.json()["updated_ids"] == [s1]
    assert store.count_archived_sessions(admin.user_id) == 0
