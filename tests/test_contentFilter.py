from __future__ import annotations

import json
import time
import unittest
from dataclasses import FrozenInstanceError, asdict

from memoryOs.contentFilter import ContentFilter, FilterAction


class ContentFilterTests(unittest.TestCase):
    def test_known_credential_is_replaced_with_typed_placeholder(self) -> None:
        token = "ghp_0123456789abcdefghijklmnopqrstuvwxyz"

        result = ContentFilter().scan(f"token={token}")

        self.assertEqual(result.action, FilterAction.REDACTED)
        self.assertEqual(result.text, "token=[REDACTED:GITHUB_TOKEN]")
        self.assertEqual(result.findings[0].kind, "github_token")

    def test_fine_grained_github_token_is_redacted_in_unstructured_text(self) -> None:
        token = "github_pat_" + "Ab3" * 27 + "Z"

        result = ContentFilter().scan(f"pasted credential: {token}")

        self.assertEqual(result.action, FilterAction.REDACTED)
        self.assertEqual(result.text, "pasted credential: [REDACTED:GITHUB_TOKEN]")
        self.assertEqual(result.findings[0].kind, "github_token")

    def test_github_token_detection_is_bounded(self) -> None:
        shortCandidate = "github_pat_short"
        overlongCandidate = "github_pat_" + "A" * 256
        text = f"{shortCandidate} {overlongCandidate}"

        result = ContentFilter().scan(text)

        self.assertEqual(result.action, FilterAction.ACCEPTED)
        self.assertEqual(result.text, text)

    def test_private_key_is_quarantined_without_returning_plaintext(self) -> None:
        private_key = "\n".join(
            [
                "-----BEGIN " + "PRIVATE KEY-----",
                "cHJpdmF0ZS1rZXkt" + "bWF0ZXJpYWw=",
                "-----END " + "PRIVATE KEY-----",
            ]
        )

        result = ContentFilter().scan(private_key)

        self.assertEqual(result.action, FilterAction.QUARANTINED)
        self.assertIsNone(result.text)
        self.assertEqual(result.findings[0].kind, "private_key")

    def test_encrypted_private_key_is_quarantined(self) -> None:
        result = ContentFilter().scan(
            "\n".join(
                [
                    "-----BEGIN " + "ENCRYPTED PRIVATE KEY-----",
                    "cHJpdmF0ZS1rZXkt" + "bWF0ZXJpYWw=",
                    "-----END " + "ENCRYPTED PRIVATE KEY-----",
                ]
            )
        )

        self.assertEqual(result.action, FilterAction.QUARANTINED)
        self.assertIsNone(result.text)
        self.assertEqual(result.findings[0].kind, "private_key")

    def test_cookie_header_is_quarantined(self) -> None:
        result = ContentFilter().scan("Cookie: sessionId=abc123; theme=dark")

        self.assertEqual(result.action, FilterAction.QUARANTINED)
        self.assertIsNone(result.text)
        self.assertEqual(result.findings[0].kind, "cookie")

    def test_unknown_high_entropy_credential_is_quarantined(self) -> None:
        sampleValue = "".join(("aZ9+3kLm7/", "Qx2vNp8Rb4", "Tc6Wd1Yf0HsJ"))

        result = ContentFilter().scan(f'api_secret = "{sampleValue}"')

        self.assertEqual(result.action, FilterAction.QUARANTINED)
        self.assertIsNone(result.text)
        self.assertEqual(result.findings[0].kind, "high_entropy_credential")

    def test_prefixed_unknown_high_entropy_credential_is_quarantined(self) -> None:
        sampleValue = "".join(("aZ9+3kLm7/", "Qx2vNp8Rb4", "Tc6Wd1Yf0HsJ"))

        result = ContentFilter().scan(f'client_secret = "{sampleValue}"')

        self.assertEqual(result.action, FilterAction.QUARANTINED)
        self.assertIsNone(result.text)
        self.assertEqual(result.findings[0].kind, "high_entropy_credential")

    def test_unknown_high_entropy_bearer_credential_is_quarantined(self) -> None:
        sampleValue = "".join(("aZ9+3kLm7.", "Qx2vNp8Rb4", "Tc6Wd1Yf0HsJ"))

        result = ContentFilter().scan(f"Authorization: Bearer {sampleValue}")

        self.assertEqual(result.action, FilterAction.QUARANTINED)
        self.assertIsNone(result.text)
        self.assertEqual(result.findings[0].kind, "explicit_credential")

    def test_compound_secret_key_assignments_are_quarantined(self) -> None:
        sampleValue = "".join(("aZ9+3kLm7", "Qx2vNp8Rb4", "Tc6Wd1Yf0HsJ", "5Ue7Gi9K"))

        for name in ("AWS_SECRET_ACCESS_KEY", "PAYMENTS_SECRET_KEY"):
            with self.subTest(name=name):
                result = ContentFilter().scan(f'{name}="{sampleValue}"')

                self.assertEqual(result.action, FilterAction.QUARANTINED)
                self.assertIsNone(result.text)
                self.assertEqual(result.findings[0].kind, "high_entropy_credential")

    def test_short_explicit_credential_assignments_are_quarantined(self) -> None:
        cases = (
            ('{"password":"p4ss"}', "p4ss"),
            ("{'secret': 'aaaa'}", "aaaa"),
            ("token=abc", "abc"),
            ("credential: demo", "demo"),
            ('"api_key" = "local"', "local"),
            ("access-key: low", "low"),
            ("privateKey = placeholder", "placeholder"),
        )

        for text, credential in cases:
            with self.subTest(text=text):
                result = ContentFilter().scan(text)

                self.assertEqual(result.action, FilterAction.QUARANTINED)
                self.assertIsNone(result.text)
                self.assertEqual(result.findings[0].kind, "explicit_credential")
                metadata = json.dumps(
                    {
                        "action": result.action,
                        "filterVersion": result.filterVersion,
                        "findings": [asdict(item) for item in result.findings],
                    },
                    default=str,
                )
                self.assertNotIn(credential, metadata)

    def test_natural_language_credential_statements_are_quarantined(self) -> None:
        cases = (
            "Remember that my database password is sample-passphrase",
            "The deploy key for prod is sample-deploy-value",
            "Our API token was sample-token-value",
            "My client secret equals sample-client-value",
        )

        for text in cases:
            with self.subTest(text=text):
                result = ContentFilter().scan(text)

                self.assertEqual(result.action, FilterAction.QUARANTINED)
                self.assertIsNone(result.text)
                self.assertEqual(result.findings[0].kind, "explicit_credential")

    def test_near_grammar_credential_statements_are_quarantined(self) -> None:
        cases = (
            "My database password is: sample-passphrase",
            "My password for the router is sample-passphrase",
            "The secret for prod is sample-secret-value",
        )

        for text in cases:
            with self.subTest(text=text):
                result = ContentFilter().scan(text)

                self.assertEqual(result.action, FilterAction.QUARANTINED)
                self.assertIsNone(result.text)
                self.assertEqual(result.findings[0].kind, "explicit_credential")

    def test_unstructured_jwt_is_quarantined(self) -> None:
        sampleJwt = ".".join(
            ("eyJhbGciOiJIUzI1NiJ9", "eyJzdWIiOiIxMjM0NTY3ODkwIn0", "signaturevalue")
        )

        result = ContentFilter().scan(f"Pasted bearer value {sampleJwt}")

        self.assertEqual(result.action, FilterAction.QUARANTINED)
        self.assertIsNone(result.text)
        self.assertEqual(result.findings[0].kind, "explicit_credential")

    def test_unstructured_google_api_key_is_redacted(self) -> None:
        key = "AIza" + "Ab3_" * 8 + "XYZ"

        result = ContentFilter().scan(f"Pasted key {key}")

        self.assertEqual(result.action, FilterAction.REDACTED)
        self.assertEqual(result.text, "Pasted key [REDACTED:GOOGLE_API_KEY]")
        self.assertEqual(result.findings[0].kind, "google_api_key")

    def test_google_api_key_family_accepts_a_trailing_url_safe_symbol(self) -> None:
        key = "AIza" + "A" * 34 + "-"

        result = ContentFilter().scan(f"Pasted key {key}")

        self.assertEqual(result.action, FilterAction.REDACTED)
        self.assertEqual(result.text, "Pasted key [REDACTED:GOOGLE_API_KEY]")

    def test_long_low_entropy_explicit_credential_is_bounded_and_quarantined(
        self,
    ) -> None:
        credential = "a" * 10_000

        result = ContentFilter().scan(f'"password": "{credential}"')

        self.assertEqual(result.action, FilterAction.QUARANTINED)
        self.assertIsNone(result.text)
        self.assertEqual(result.findings[0].kind, "explicit_credential")

    def test_known_token_assignment_keeps_typed_redaction(self) -> None:
        token = "ghp_0123456789abcdefghijklmnopqrstuvwxyz"

        result = ContentFilter().scan(f'{{"token":"{token}"}}')

        self.assertEqual(result.action, FilterAction.REDACTED)
        self.assertEqual(result.text, '{"token":"[REDACTED:GITHUB_TOKEN]"}')
        self.assertEqual(result.findings[0].kind, "github_token")

    def test_natural_language_policy_change_increments_filter_version(self) -> None:
        result = ContentFilter().scan('"password":"short"')

        self.assertEqual(result.filterVersion, "5")

    def test_all_unmatched_bearer_credentials_are_quarantined(self) -> None:
        cases = (
            "Authorization: Bearer abc",
            '{"Authorization":"Bearer lowentropy"}',
        )

        for text in cases:
            with self.subTest(text=text):
                result = ContentFilter().scan(text)

                self.assertEqual(result.action, FilterAction.QUARANTINED)
                self.assertIsNone(result.text)
                self.assertEqual(result.findings[0].kind, "explicit_credential")

    def test_known_token_must_cover_the_entire_assigned_credential_value(self) -> None:
        token = "ghp_0123456789abcdefghijklmnopqrstuvwxyz"

        exact = ContentFilter().scan(f'{{"token":"{token}"}}')
        prefixed = ContentFilter().scan(f'{{"token":"prefix{token}"}}')
        suffixed = ContentFilter().scan(f'{{"token":"{token}suffix"}}')

        self.assertEqual(exact.action, FilterAction.REDACTED)
        for result in (prefixed, suffixed):
            self.assertEqual(result.action, FilterAction.QUARANTINED)
            self.assertIsNone(result.text)

    def test_camel_case_and_compound_credential_fields_are_quarantined(self) -> None:
        fields = (
            "secretKey",
            "paymentSecretKey",
            "authKey",
            "sessionKey",
            "paymentSecretKeyProduction",
        )

        for field in fields:
            with self.subTest(field=field):
                result = ContentFilter().scan(f'{field}="short"')

                self.assertEqual(result.action, FilterAction.QUARANTINED)
                self.assertIsNone(result.text)
                self.assertEqual(result.findings[0].kind, "explicit_credential")

    def test_json_serialized_cookie_and_authorization_headers_are_quarantined(
        self,
    ) -> None:
        cookie = ContentFilter().scan('{"Cookie":"session=short"}')
        authorization = ContentFilter().scan('{"Authorization":"Bearer short"}')

        self.assertEqual(cookie.action, FilterAction.QUARANTINED)
        self.assertEqual(cookie.findings[0].kind, "cookie")
        self.assertIsNone(cookie.text)
        self.assertEqual(authorization.action, FilterAction.QUARANTINED)
        self.assertEqual(authorization.findings[0].kind, "explicit_credential")
        self.assertIsNone(authorization.text)

    def test_authorization_headers_quarantine_every_scheme_and_map_style(
        self,
    ) -> None:
        cases = (
            "Authorization: Basic short",
            "Authorization: Token short",
            "Authorization: Bearer ghp_0123456789abcdefghijklmnopqrstuvwxyz",
            "Proxy-Authorization: Negotiate short",
            '{"Authorization":"Basic short"}',
            "{'Authorization': 'Token short'}",
            '{"Proxy-Authorization":"Basic short"}',
            "{'Proxy-Authorization': 'Token short'}",
        )

        for text in cases:
            with self.subTest(text=text):
                result = ContentFilter().scan(text)

                self.assertEqual(result.action, FilterAction.QUARANTINED)
                self.assertIsNone(result.text)
                self.assertEqual(result.findings[0].kind, "explicit_credential")

    def test_many_redactions_complete_with_linear_output_assembly(self) -> None:
        token = "ghp_0123456789abcdefghijklmnopqrstuvwxyz"
        text = " ".join([token] * 1_500)

        started = time.perf_counter()
        result = ContentFilter().scan(text)
        elapsed = time.perf_counter() - started

        self.assertEqual(result.action, FilterAction.REDACTED)
        self.assertEqual(result.findings[0].count, 1_500)
        self.assertEqual(result.text.count("[REDACTED:GITHUB_TOKEN]"), 1_500)
        self.assertLess(elapsed, 1.0)

    def test_ordinary_compound_hash_assignment_is_preserved(self) -> None:
        code = 'SOURCE_HASH="0123456789abcdef0123456789abcdef0123456789abcdef"'

        result = ContentFilter().scan(code)

        self.assertEqual(result.action, FilterAction.ACCEPTED)
        self.assertEqual(result.text, code)

    def test_ordinary_code_and_noncredential_hashes_are_preserved(self) -> None:
        code = (
            "def digest(payload: bytes) -> str:\n"
            "    return sha256(payload).hexdigest()\n"
            'exampleDigest = "0123456789abcdef0123456789abcdef"'
        )

        result = ContentFilter().scan(code)

        self.assertEqual(result.action, FilterAction.ACCEPTED)
        self.assertEqual(result.text, code)
        self.assertEqual(result.findings, ())

    def test_benign_high_entropy_text_without_credential_context_is_preserved(
        self,
    ) -> None:
        cases = (
            "Build digest aZ9+3kLm7Qx2vNp8Rb4Tc6Wd1Yf0HsJ5Ue7Gi9K passed.",
            "The secret is deliberate practice.",
            "My key is C-major.",
        )

        for text in cases:
            with self.subTest(text=text):
                result = ContentFilter().scan(text)

                self.assertEqual(result.action, FilterAction.ACCEPTED)
                self.assertEqual(result.text, text)
                self.assertEqual(result.findings, ())

    def test_metadata_never_contains_raw_credential_value(self) -> None:
        token = "ghp_0123456789abcdefghijklmnopqrstuvwxyz"

        result = ContentFilter().scan(f"token={token}")
        metadata = json.dumps(
            {
                "action": result.action,
                "filterVersion": result.filterVersion,
                "findings": [asdict(finding) for finding in result.findings],
            },
            default=str,
        )

        self.assertNotIn(token, metadata)

    def test_oversized_utf8_input_is_quarantined(self) -> None:
        result = ContentFilter(maxInputBytes=8).scan("é" * 5)

        self.assertEqual(result.action, FilterAction.QUARANTINED)
        self.assertIsNone(result.text)
        self.assertEqual(result.findings[0].kind, "input_too_large")

    def test_filter_result_is_immutable(self) -> None:
        result = ContentFilter().scan("safe text")

        with self.assertRaises(FrozenInstanceError):
            result.text = "changed"  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
