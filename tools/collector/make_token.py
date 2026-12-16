"""수집용 focusStream 토큰 (12시간). 사용: python make_token.py 참가자번호"""
import os
import sys
import time

import jwt

user_id = int(sys.argv[1].lstrip("Pp"))
now = int(time.time())
print(jwt.encode({"type": "FOCUS_STREAM", "sessionId": now, "userId": user_id,
                  "focusSensitivity": "NORMAL", "exp": now + 12 * 3600},
                 os.environ["FOCUS_STREAM_SECRET"], algorithm="HS256"))
