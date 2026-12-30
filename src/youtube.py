import json
import re
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlencode, urlparse
from urllib.request import Request, urlopen

VIDEO_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{11}$")
API_URL = "https://youtube.googleapis.com/youtube/v3"


def extract_video_id(url):
    value = url.strip()
    if not value:
        raise ValueError("Enter a YouTube video URL.")
    if "://" not in value:
        value = "https://" + value

    parsed = urlparse(value)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError("Use an http or https YouTube video URL.")
    host = (parsed.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]

    video_id = None
    if host == "youtu.be":
        video_id = parsed.path.strip("/").split("/")[0]
    elif host in {"youtube.com", "m.youtube.com", "music.youtube.com"}:
        if parsed.path == "/watch":
            video_id = parse_qs(parsed.query).get("v", [None])[0]
        else:
            parts = parsed.path.strip("/").split("/")
            if len(parts) == 2 and parts[0] in {"shorts", "embed", "live"}:
                video_id = parts[1]

    if not video_id or not VIDEO_ID_PATTERN.fullmatch(video_id):
        raise ValueError("That doesn't look like a supported YouTube video URL.")
    return video_id


def _api_request(api_key, params):
    endpoint = params["endpoint"]
    query_params = {key: value for key, value in params.items() if key != "endpoint"}
    query = urlencode({**query_params, "key": api_key})
    request = Request(f"{API_URL}/{endpoint}?{query}")
    try:
        with urlopen(request, timeout=20) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        body = error.read().decode("utf-8", "replace")
        try:
            payload = json.loads(body)
        except json.JSONDecodeError:
            message = body or str(error)
        else:
            api_error = payload.get("error", {}) if isinstance(payload, dict) else {}
            message = api_error.get("message", str(error))
        raise RuntimeError(f"YouTube API error ({error.code}): {message}") from error
    except (URLError, TimeoutError) as error:
        raise RuntimeError(f"Couldn't reach the YouTube API: {error}") from error


def _add_comment(comments, seen_ids, item):
    snippet = item.get("snippet", {})
    text = snippet.get("textOriginal") or snippet.get("textDisplay") or ""
    comment_id = item.get("id")
    if text and (not comment_id or comment_id not in seen_ids):
        comments.append(text)
        if comment_id:
            seen_ids.add(comment_id)


def _add_replies(comments, seen_ids, api_key, thread, limit):
    snippet = thread.get("snippet", {})
    top_comment_id = snippet.get("topLevelComment", {}).get("id")
    replies = thread.get("replies", {}).get("comments", [])
    for reply in replies:
        if len(comments) >= limit:
            return
        _add_comment(comments, seen_ids, reply)

    if not top_comment_id or len(comments) >= limit:
        return
    if len(replies) >= snippet.get("totalReplyCount", 0):
        return

    page_token = None
    while len(comments) < limit:
        params = {
            "endpoint": "comments",
            "part": "snippet",
            "parentId": top_comment_id,
            "maxResults": min(100, limit - len(comments)),
            "textFormat": "plainText",
        }
        if page_token:
            params["pageToken"] = page_token
        page = _api_request(api_key, params)
        for reply in page.get("items", []):
            _add_comment(comments, seen_ids, reply)
            if len(comments) >= limit:
                break
        page_token = page.get("nextPageToken")
        if not page_token:
            break


def fetch_comments(video_id, api_key, limit=500, include_replies=True):
    if not api_key or not api_key.strip():
        raise ValueError("Enter a YouTube Data API key.")
    if not VIDEO_ID_PATTERN.fullmatch(video_id):
        raise ValueError("The YouTube video ID is invalid.")
    if not 1 <= limit <= 5000:
        raise ValueError("Choose a comment limit between 1 and 5,000.")

    comments = []
    seen_ids = set()
    page_token = None
    while len(comments) < limit:
        params = {
            "endpoint": "commentThreads",
            "part": "snippet,replies",
            "videoId": video_id,
            "maxResults": min(100, limit - len(comments)),
            "textFormat": "plainText",
        }
        if page_token:
            params["pageToken"] = page_token
        page = _api_request(api_key, params)
        for thread in page.get("items", []):
            top_comment = thread.get("snippet", {}).get("topLevelComment", {})
            _add_comment(comments, seen_ids, top_comment)
            if include_replies and len(comments) < limit:
                _add_replies(comments, seen_ids, api_key, thread, limit)
            if len(comments) >= limit:
                break
        page_token = page.get("nextPageToken")
        if not page_token:
            break
    return comments
