"""Unit and API tests for Authentication and JWT RBAC."""
import sys
import unittest
import uuid
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from jose import JWTError, jwt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.core.security import (
    ALGORITHM,
    SECRET_KEY,
    create_access_token,
    create_refresh_token,
    decode_access_token,
    decode_refresh_token,
    hash_password,
    verify_password,
)
from app.database.connection import get_db
from app.main import app
from app.models.user import User


class FakeAuthDB:
    """In-memory mock DB session for auth unit tests."""

    def __init__(self):
        self.users: dict[uuid.UUID, User] = {}
        self.added = []

    def scalar(self, query):
        # Inspect query entity/filters
        q_str = str(query).lower()
        if "from users" in q_str:
            # Query by email or username
            for u in self.users.values():
                if f"'{u.email.lower()}'" in q_str or f"= '{u.email}'" in q_str:
                    return u
                if f"'{u.username.lower()}'" in q_str or f"= '{u.username}'" in q_str:
                    return u
        return None

    def get(self, model, ident):
        if model == User:
            if isinstance(ident, str):
                try:
                    ident = uuid.UUID(ident)
                except ValueError:
                    pass
            return self.users.get(ident)
        return None

    def add(self, obj):
        if isinstance(obj, User):
            if not obj.id:
                obj.id = uuid.uuid4()
            self.users[obj.id] = obj
            self.added.append(obj)

    def commit(self):
        pass

    def rollback(self):
        pass

    def refresh(self, obj):
        pass


class TestSecurityUtilities(unittest.TestCase):
    """Test password hashing and JWT token utility functions."""

    def test_password_hashing_and_verification(self):
        plain = "CorrectHorseBatteryStaple123!"
        hashed = hash_password(plain)
        self.assertNotEqual(plain, hashed)
        self.assertTrue(verify_password(plain, hashed))
        self.assertFalse(verify_password("WrongPassword!", hashed))

    def test_create_and_decode_access_token(self):
        user_id = str(uuid.uuid4())
        email = "alice@example.com"
        token = create_access_token(user_id, email)
        payload = decode_access_token(token)
        self.assertEqual(payload["sub"], user_id)
        self.assertEqual(payload["email"], email)
        self.assertEqual(payload["type"], "access")

    def test_create_and_decode_refresh_token(self):
        user_id = str(uuid.uuid4())
        token = create_refresh_token(user_id)
        payload = decode_refresh_token(token)
        self.assertEqual(payload["sub"], user_id)
        self.assertEqual(payload["type"], "refresh")

    def test_decode_access_token_with_refresh_type_raises(self):
        user_id = str(uuid.uuid4())
        refresh_tok = create_refresh_token(user_id)
        with self.assertRaises(JWTError):
            decode_access_token(refresh_tok)

    def test_decode_refresh_token_with_access_type_raises(self):
        user_id = str(uuid.uuid4())
        access_tok = create_access_token(user_id, "bob@example.com")
        with self.assertRaises(JWTError):
            decode_refresh_token(access_tok)

    def test_decode_invalid_token_raises(self):
        with self.assertRaises(JWTError):
            decode_access_token("this.is.not.a.valid.jwt")


class TestAuthEndpoints(unittest.TestCase):
    """Test auth API endpoints (/register, /login, /refresh, /me)."""

    def setUp(self):
        self.fake_db = FakeAuthDB()
        self.client = TestClient(app)

        def _override_get_db():
            yield self.fake_db

        app.dependency_overrides[get_db] = _override_get_db

    def tearDown(self):
        app.dependency_overrides.clear()

    def test_register_success(self):
        payload = {
            "email": "newuser@example.com",
            "username": "newuser",
            "password": "SecurePassword123!",
        }
        res = self.client.post("/api/auth/register", json=payload)
        self.assertEqual(res.status_code, 201)
        data = res.json()
        self.assertEqual(data["email"], "newuser@example.com")
        self.assertEqual(data["username"], "newuser")
        self.assertIn("id", data)

    def test_register_duplicate_email_conflict(self):
        # Pre-seed user
        existing_user = User(
            id=uuid.uuid4(),
            email="existing@example.com",
            username="existinguser",
            hashed_password=hash_password("password123"),
            is_active=True,
            is_superuser=False,
        )
        self.fake_db.users[existing_user.id] = existing_user

        with patch("app.api.auth.select") as mock_select:
            # First select query returns existing user on email check
            self.fake_db.scalar = MagicMock(return_value=existing_user)
            payload = {
                "email": "existing@example.com",
                "username": "othername",
                "password": "Password123!",
            }
            res = self.client.post("/api/auth/register", json=payload)
            self.assertEqual(res.status_code, 409)
            self.assertIn("already exists", res.json()["detail"].lower())

    def test_login_success(self):
        plain_pw = "Password123!"
        user = User(
            id=uuid.uuid4(),
            email="login@example.com",
            username="loginuser",
            hashed_password=hash_password(plain_pw),
            is_active=True,
            is_superuser=False,
        )
        self.fake_db.users[user.id] = user
        self.fake_db.scalar = MagicMock(return_value=user)

        res = self.client.post(
            "/api/auth/login",
            json={"email": "login@example.com", "password": plain_pw},
        )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertIn("access_token", data)
        self.assertIn("refresh_token", data)
        self.assertEqual(data["token_type"], "bearer")

    def test_login_invalid_password(self):
        user = User(
            id=uuid.uuid4(),
            email="login@example.com",
            username="loginuser",
            hashed_password=hash_password("CorrectPassword"),
            is_active=True,
            is_superuser=False,
        )
        self.fake_db.scalar = MagicMock(return_value=user)

        res = self.client.post(
            "/api/auth/login",
            json={"email": "login@example.com", "password": "WrongPassword"},
        )
        self.assertEqual(res.status_code, 401)
        self.assertIn("Invalid email or password", res.json()["detail"])

    def test_login_inactive_user_forbidden(self):
        user = User(
            id=uuid.uuid4(),
            email="inactive@example.com",
            username="inactiveuser",
            hashed_password=hash_password("Password123!"),
            is_active=False,
            is_superuser=False,
        )
        self.fake_db.scalar = MagicMock(return_value=user)

        res = self.client.post(
            "/api/auth/login",
            json={"email": "inactive@example.com", "password": "Password123!"},
        )
        self.assertEqual(res.status_code, 403)
        self.assertIn("disabled", res.json()["detail"].lower())

    def test_refresh_token_success(self):
        user_id = uuid.uuid4()
        user = User(
            id=user_id,
            email="user@example.com",
            username="testuser",
            hashed_password="pw",
            is_active=True,
            is_superuser=False,
        )
        self.fake_db.users[user_id] = user

        token = create_refresh_token(str(user_id))
        res = self.client.post("/api/auth/refresh", json={"refresh_token": token})
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertIn("access_token", data)
        self.assertEqual(data["refresh_token"], token)

    def test_refresh_token_invalid_or_expired(self):
        res = self.client.post("/api/auth/refresh", json={"refresh_token": "bogus.token.here"})
        self.assertEqual(res.status_code, 401)

    def test_me_endpoint_with_valid_token(self):
        user_id = uuid.uuid4()
        user = User(
            id=user_id,
            email="alice@example.com",
            username="alice",
            hashed_password="hashed_pw",
            is_active=True,
            is_superuser=False,
        )
        self.fake_db.users[user_id] = user

        access_token = create_access_token(str(user_id), "alice@example.com")
        res = self.client.get(
            "/api/auth/me",
            headers={"Authorization": f"Bearer {access_token}"},
        )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["email"], "alice@example.com")
        self.assertEqual(data["username"], "alice")

    def test_me_endpoint_without_token_unauthorized(self):
        res = self.client.get("/api/auth/me")
        self.assertEqual(res.status_code, 401)


if __name__ == "__main__":
    unittest.main()
