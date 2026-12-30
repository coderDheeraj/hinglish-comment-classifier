import json
import unittest
from io import BytesIO
from urllib.parse import parse_qs, urlparse
from unittest.mock import patch

from src.youtube import extract_video_id, fetch_comments


class YouTubeTests(unittest.TestCase):
    def test_extracts_supported_video_urls(self):
        video_id = "dQw4w9WgXcQ"
        urls = [
            f"https://www.youtube.com/watch?v={video_id}&list=playlist",
            f"https://youtu.be/{video_id}",
            f"https://youtube.com/shorts/{video_id}",
            f"https://m.youtube.com/embed/{video_id}",
        ]
        for url in urls:
            with self.subTest(url=url):
                self.assertEqual(extract_video_id(url), video_id)

    def test_rejects_non_video_urls(self):
        for url in ["", "https://example.com/watch?v=dQw4w9WgXcQ", "not a url"]:
            with self.subTest(url=url):
                with self.assertRaises(ValueError):
                    extract_video_id(url)

    def test_fetches_top_level_comments_and_replies_up_to_limit(self):
        responses = [
            {
                "items": [
                    {
                        "snippet": {
                            "topLevelComment": {
                                "id": "root",
                                "snippet": {"textOriginal": "Nice video"},
                            },
                            "totalReplyCount": 2,
                        },
                        "replies": {
                            "comments": [
                                {
                                    "id": "reply",
                                    "snippet": {"textOriginal": "Thank you"},
                                }
                            ]
                        },
                    }
                ],
                "nextPageToken": "next",
            },
            {
                "items": [
                    {
                        "id": "reply",
                        "snippet": {"textOriginal": "Thank you"},
                    },
                    {
                        "id": "reply-2",
                        "snippet": {"textOriginal": "Glad you liked it"},
                    },
                ]
            },
            {
                "items": [
                    {
                        "snippet": {
                            "topLevelComment": {
                                "id": "second",
                                "snippet": {"textOriginal": "Very helpful"},
                            },
                            "totalReplyCount": 0,
                        }
                    }
                ]
            },
        ]
        mocked_responses = [
            BytesIO(json.dumps(response).encode("utf-8"))
            for response in responses
        ]

        with patch("src.youtube.urlopen", side_effect=mocked_responses) as request:
            comments = fetch_comments("dQw4w9WgXcQ", "test-key", limit=4)

        self.assertEqual(
            comments,
            ["Nice video", "Thank you", "Glad you liked it", "Very helpful"],
        )
        self.assertEqual(request.call_count, 3)
        query = parse_qs(urlparse(request.call_args_list[0].args[0].full_url).query)
        self.assertEqual(query["part"], ["snippet,replies"])
        self.assertEqual(query["key"], ["test-key"])
        self.assertNotIn("endpoint", query)

    def test_api_key_is_required(self):
        with self.assertRaisesRegex(ValueError, "API key"):
            fetch_comments("dQw4w9WgXcQ", "", limit=10)


if __name__ == "__main__":
    unittest.main()
