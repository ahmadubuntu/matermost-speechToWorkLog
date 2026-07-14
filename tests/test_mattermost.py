"""Tests for Mattermost client (mocked)."""

from unittest.mock import MagicMock, patch

import pytest

from daemon.config import MattermostConfig
from daemon.mattermost.client import MattermostAPIError, MattermostClient


@pytest.fixture
def client():
    return MattermostClient(
        MattermostConfig(
            url="https://mm.example.com",
            token="test-token",
            channel_id="channel123",
        )
    )


def _ok_response(payload: dict) -> MagicMock:
    mock_response = MagicMock()
    mock_response.is_success = True
    mock_response.status_code = 200
    mock_response.json.return_value = payload
    return mock_response


def test_post_message(client):
    mock_response = _ok_response(
        {
            "id": "post1",
            "channel_id": "channel123",
            "message": "hello",
        }
    )

    with patch("httpx.Client") as mock_client_cls:
        mock_client = MagicMock()
        mock_client.__enter__ = MagicMock(return_value=mock_client)
        mock_client.__exit__ = MagicMock(return_value=False)
        mock_client.request.return_value = mock_response
        mock_client_cls.return_value = mock_client

        result = client.post_message("hello")

    assert result.post_id == "post1"
    assert result.message == "hello"
    mock_client.request.assert_called_once_with(
        "POST",
        "/api/v4/posts",
        json={"channel_id": "channel123", "message": "hello"},
    )


def test_post_requires_channel(client):
    client._config.channel_id = ""
    with pytest.raises(ValueError, match="channel_id"):
        client.post_message("hello")


def test_403_raises_api_error_without_retry(client):
    mock_response = MagicMock()
    mock_response.is_success = False
    mock_response.status_code = 403
    mock_response.reason_phrase = "Forbidden"
    mock_response.json.return_value = {
        "id": "api.context.permissions.app_error",
        "message": "You do not have the appropriate permissions.",
        "detailed_error": "",
    }

    with patch("httpx.Client") as mock_client_cls:
        mock_client = MagicMock()
        mock_client.__enter__ = MagicMock(return_value=mock_client)
        mock_client.__exit__ = MagicMock(return_value=False)
        mock_client.request.return_value = mock_response
        mock_client_cls.return_value = mock_client

        with pytest.raises(MattermostAPIError) as exc_info:
            client.post_message("hello")

    assert exc_info.value.status_code == 403
    assert "permissions" in exc_info.value.message.lower()
    assert mock_client.request.call_count == 1
