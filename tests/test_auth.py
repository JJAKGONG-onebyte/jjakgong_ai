"""메인 서버(Spring, jjwt)가 발급하는 focusStream 토큰과의 호환."""
import time
import uuid

import jwt
import pytest

from app.auth import InvalidToken, verify_token

SECRET = "test-secret-test-secret-test-secret-1234"


def spring_style_token(**override):
    """FocusStreamTokenIssuer와 같은 모양: jti, sub, type, sessionId, userId, focusSensitivity, iat, exp."""
    now = int(time.time())
    claims = {"jti": str(uuid.uuid4()), "sub": "1", "type": "FOCUS_STREAM", "sessionId": 301,
              "userId": 1, "focusSensitivity": "HIGH", "iat": now, "exp": now + 7200}
    claims.update(override)
    return jwt.encode(claims, SECRET, algorithm="HS256")


def test_Spring_형식_토큰을_받는다():
    claims = verify_token(spring_style_token(), SECRET)
    assert (claims.session_id, claims.user_id, claims.focus_sensitivity) == (301, 1, "HIGH")


def test_강도가_없거나_이상하면_NORMAL():
    assert verify_token(spring_style_token(focusSensitivity=None), SECRET).focus_sensitivity == "NORMAL"
    assert verify_token(spring_style_token(focusSensitivity="MAX"), SECRET).focus_sensitivity == "NORMAL"


def test_로그인_토큰은_거절한다():
    with pytest.raises(InvalidToken):
        verify_token(spring_style_token(type="access"), SECRET)


def test_HS512로_서명되면_거절한다():
    token = jwt.encode({"type": "FOCUS_STREAM", "sessionId": 1, "userId": 1, "exp": int(time.time()) + 60},
                       SECRET * 2, algorithm="HS512")
    with pytest.raises(InvalidToken):
        verify_token(token, SECRET * 2)
