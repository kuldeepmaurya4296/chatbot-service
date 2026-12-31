"""Development utility generating test JWT tokens for verified real team members and roles."""
from __future__ import annotations

import argparse
import sys
from datetime import timedelta

from app.auth.jwt import create_access_token
from app.config import settings


def generate_dev_tokens(
    company_id: str | None = None,
    expire_minutes: int = 1440,
) -> dict[str, str]:
    """Generates test tokens for verified company team members with optional company scope."""
    delta = timedelta(minutes=max(1, expire_minutes))
    clean_co = company_id.strip() if isinstance(company_id, str) and company_id.strip() else None
    return {
        "super_admin": create_access_token("atul_bangre", "super-admin", expires_delta=delta, company_id=clean_co),
        "founder": create_access_token("abdul_quadir", "founder", expires_delta=delta, company_id=clean_co),
        "hr": create_access_token("disha_damwani", "hr", expires_delta=delta, company_id=clean_co),
        "operations": create_access_token("zainab_husain", "operations", expires_delta=delta, company_id=clean_co),
        "employee_vivek": create_access_token("vivek_parihar", "employee", expires_delta=delta, company_id=clean_co),
        "employee_aashi": create_access_token("aashi_jain", "employee", expires_delta=delta, company_id=clean_co),
        "client": create_access_token("client_portal_user", "client", expires_delta=delta, company_id=clean_co),
    }


def _parse_args() -> argparse.Namespace:
    """Parses CLI options for tenant scope, TTL, JSON bundle, and optional role filtering."""
    parser = argparse.ArgumentParser(description="Generate local/staging JWT access tokens.")
    parser.add_argument("--company-id", default=None, help="Optional tenant company_id claim")
    parser.add_argument("--expire-minutes", type=int, default=1440, help="Token TTL in minutes (default: 1440)")
    parser.add_argument("--days", type=int, default=None, help="Token TTL in days (overrides --expire-minutes)")
    parser.add_argument("--role", default=None, help="Optional role filter (e.g. super-admin)")
    parser.add_argument("--json", action="store_true", help="Output role-mapped JSON bundle for one-click dev UI paste")
    return parser.parse_args()


def _print_persona(role: str, user_id: str, title: str, token: str, sample_q: str, sep: str) -> None:
    """Prints token and sample curl command for a single verified persona."""
    print(f"\n{title} | user_id: '{user_id}' | role: '{role}'")
    print(f"Token:\n{token}")
    print("\nCurl Test Command:")
    print(
        f'curl -X POST http://localhost:8000/chat '
        f'-H "Authorization: Bearer {token}" '
        f'-H "Content-Type: application/json" '
        f'-d \'{{"message": "{sample_q}"}}\''
    )
    print(sep)


def main() -> None:
    """Prints generated development JWT tokens aligned with active tenant isolation configuration."""
    args = _parse_args()
    ttl_minutes = (args.days * 1440) if args.days else max(1, args.expire_minutes)
    clean_co = args.company_id.strip() if isinstance(args.company_id, str) and args.company_id.strip() else None

    if settings.require_tenant_isolation and not clean_co:
        print(
            "[WARN] REQUIRE_TENANT_ISOLATION=True: omitting --company-id will return HTTP 403 on protected routes.",
            file=sys.stderr,
        )
    elif not settings.require_tenant_isolation and clean_co:
        print(
            "[WARN] REQUIRE_TENANT_ISOLATION=False: un-migrated local collections without companyId/company_id may return 0 results.",
            file=sys.stderr,
        )

    tokens = generate_dev_tokens(company_id=clean_co, expire_minutes=ttl_minutes)
    if args.json:
        import json  # noqa: PLC0415

        bundle = {
            "super-admin": tokens["super_admin"],
            "founder": tokens["founder"],
            "hr": tokens["hr"],
            "operations": tokens["operations"],
            "employee": tokens["employee_vivek"],
        }
        print(json.dumps(bundle, indent=2))
        return
    sep = "─" * 68

    print("\n" + sep)
    print(
        f"FAKHRI IT SERVICES — TEAM JWT TOKENS (TTL={ttl_minutes}m | "
        f"ISOLATION={settings.require_tenant_isolation} | Company={clean_co or 'None'})"
    )
    print(sep)

    personas = [
        ("super-admin", "atul_bangre", "⚡ SUPER ADMIN (Platform Full Access)", tokens["super_admin"], "What are all company roles and scopes?"),
        ("founder", "abdul_quadir", "👑 FOUNDER (Root Access)", tokens["founder"], "What are our departments and roles?"),
        ("hr", "disha_damwani", "👥 HR MANAGEMENT", tokens["hr"], "What are the active job openings in our company?"),
        ("operations", "zainab_husain", "⚙️ HEAD OF OPERATIONS", tokens["operations"], "What Amazon FBA operations services do we provide?"),
        ("employee", "vivek_parihar", "🎬 VIDEO EDITOR (Employee)", tokens["employee_vivek"], "What are our services and job openings?"),
        ("employee", "aashi_jain", "📋 ACCOUNT MANAGER (Employee)", tokens["employee_aashi"], "How do clients contact their account manager?"),
        ("client", "client_portal_user", "🌐 CLIENT USER (Public Access Only)", tokens["client"], "What are the company contact details and services?"),
    ]

    for role, user_id, title, tok, q in personas:
        if args.role and role != args.role:
            continue
        _print_persona(role, user_id, title, tok, q, sep)


if __name__ == "__main__":
    main()
