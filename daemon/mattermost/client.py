"""Mattermost REST API v4 client."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import httpx

from daemon.config import MattermostConfig

logger = logging.getLogger(__name__)

MAX_RETRIES = 3
RETRY_BACKOFF = 2.0
# Do not retry permanent client errors
NO_RETRY_STATUSES = {400, 401, 403, 404}


class MattermostAPIError(Exception):
    def __init__(self, status_code: int, message: str, detail: str = "") -> None:
        self.status_code = status_code
        self.message = message
        self.detail = detail
        super().__init__(f"Mattermost API {status_code}: {message}" + (f" — {detail}" if detail else ""))


@dataclass
class PostResult:
    post_id: str
    channel_id: str
    message: str


class MattermostClient:
    def __init__(self, config: MattermostConfig) -> None:
        self._config = config
        self._base = config.url.rstrip("/")
        self._headers = {
            "Authorization": f"Bearer {config.token}",
            "Content-Type": "application/json",
        }

    def _client(self) -> httpx.Client:
        return httpx.Client(
            base_url=self._base,
            headers=self._headers,
            timeout=30.0,
        )

    @staticmethod
    def _error_from_response(response: httpx.Response) -> MattermostAPIError:
        message = response.reason_phrase or "error"
        detail = ""
        try:
            body = response.json()
            message = body.get("message") or body.get("id") or message
            detail = body.get("detailed_error") or body.get("request_id") or ""
        except Exception:
            detail = (response.text or "")[:300]
        return MattermostAPIError(response.status_code, message, detail)

    def _request_with_retry(self, method: str, path: str, **kwargs) -> httpx.Response:
        last_exc: Exception | None = None
        with self._client() as client:
            for attempt in range(MAX_RETRIES):
                try:
                    response = client.request(method, path, **kwargs)
                    if response.is_success:
                        return response
                    api_err = self._error_from_response(response)
                    if response.status_code in NO_RETRY_STATUSES:
                        raise api_err
                    last_exc = api_err
                    wait = RETRY_BACKOFF * (attempt + 1)
                    logger.warning("%s, retry in %.1fs", api_err, wait)
                    time.sleep(wait)
                except (httpx.TransportError, httpx.TimeoutException) as exc:
                    last_exc = exc
                    if attempt < MAX_RETRIES - 1:
                        wait = RETRY_BACKOFF * (attempt + 1)
                        logger.warning("Mattermost transport error (%s), retry in %.1fs", exc, wait)
                        time.sleep(wait)
        raise last_exc  # type: ignore[misc]

    def test_connection(self) -> dict:
        """Verify token and fetch current user info."""
        response = self._request_with_retry("GET", "/api/v4/users/me")
        return response.json()

    def get_channel(self, channel_id: str | None = None) -> dict:
        channel = channel_id or self._config.channel_id
        if not channel:
            raise ValueError("channel_id is required")
        response = self._request_with_retry("GET", f"/api/v4/channels/{channel}")
        return response.json()

    def list_my_channels(self, page: int = 0, per_page: int = 100) -> list[dict]:
        user = self.test_connection()
        user_id = user["id"]
        response = self._request_with_retry(
            "GET",
            f"/api/v4/users/{user_id}/channels",
            params={"page": page, "per_page": per_page},
        )
        return response.json()

    def post_message(self, message: str, channel_id: str | None = None) -> PostResult:
        channel = channel_id or self._config.channel_id
        if not channel:
            raise ValueError("channel_id is required")
        payload = {"channel_id": channel, "message": message}
        response = self._request_with_retry("POST", "/api/v4/posts", json=payload)
        data = response.json()
        logger.info("Posted message to Mattermost channel %s", channel)
        return PostResult(
            post_id=data["id"],
            channel_id=data["channel_id"],
            message=data["message"],
        )
