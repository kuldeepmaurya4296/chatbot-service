"""Global pytest configuration and isolated MongoDB-only test fixture setup."""
from __future__ import annotations

import os
import socket
from typing import Any, Generator

import chromadb
import pytest

# Ensure MOCK_TOKEN_DELAY_MS is zeroed out immediately for testing
os.environ["MOCK_TOKEN_DELAY_MS"] = "0"

from app.config import settings  # noqa: E402
from app.rag.bm25 import invalidate_bm25_cache  # noqa: E402
from app.rag.embedder import get_embedding_function  # noqa: E402
from app.rag.ingest import create_chunks  # noqa: E402
from app.rag.retriever import get_collection_name, invalidate_collection_cache  # noqa: E402

settings.mock_token_delay_ms = 0

LLM_NETWORK_CALLS: list[str] = []
ALLOWED_TEST_HOSTS: set[str] = {"127.0.0.1", "localhost", "::1"}

_TEST_MONGO_DOCS: list[tuple[str, str, str, str]] = [
    (
        "mongo:companies",
        "general",
        "all",
        "# Official Company Profile & Work Policies: Fakhri IT Services\n\n"
        "Brand Name: Fakhri IT Services | Legal Entity Name: Continental Mercantile Ecommerce Group.\n"
        "Established Year: 2016 | Head Office: Bhopal, Madhya Pradesh, India.\n\n"
        "## Probation & Work From Home (WFH)\n"
        "### Section 2.3: Work from Home (WFH) Policy & Remote Guidelines\n"
        "- Full-time employees undergo an initial 90-day probation period before confirmation.\n"
        "- Employees may work from home (WFH) up to 2 days per week under the hybrid remote model after probation; during the initial 90-day probation period remote work requires manager approval.\n"
        "- Core working hours on Slack for WFH and remote staff are 10:30 AM to 6:30 PM IST.\n\n"
        "## Business Travel, Meals & Expenses\n"
        "- Domestic business travel daily maximum allowance for meals is INR 1,500 per day.\n"
        "- Travel expense reimbursement claims must be submitted within 30 days of travel completion.\n"
        "- Report workplace harassment confidentially to ethics@fakhriitservices.com hotline.\n",
    ),
    (
        "mongo:leave_policy",
        "hr",
        "employee",
        "# Corporate Employee Leave & Notice Policy (FY 2026-2027)\n\n"
        "- Full-time employees receive 39 annual paid leaves per year: 12 Casual Leave (CL), 12 Sick Leave (SL), and 15 Earned Leave (EL).\n"
        "- For unplanned sick leave, inform the reporting manager in the morning before absence.\n"
        "- Unused Earned Leave can carry forward up to a maximum limit of 30 days.\n\n"
        "## Resignation Notice Period & Family Leaves\n"
        "- Notice period duration for confirmed employees who resign is 60 days (2 months).\n"
        "- During the initial 90-day probation period, notice period is 15 days.\n"
        "- Maternity leave (26 weeks paid), paternity leave (15 days paid), and child adoption leave (12 weeks paid) apply to eligible staff.\n",
    ),
    (
        "mongo:settings",
        "operations",
        "employee",
        "# Internal IT Security Settings & Helpdesk Policy\n\n"
        "## Corporate Password Policy & Device Encryption\n"
        "- Corporate passwords must have a minimum length of 12 characters with uppercase, lowercase, numbers, and symbols.\n"
        "- Passwords must rotate every 90 days; approved password manager is Bitwarden.\n"
        "- Employees must reset expired corporate passwords through the IT self-service portal.\n"
        "- Screen lock auto-activates after 5 minutes of inactivity; full disk encryption via BitLocker is mandatory.\n"
        "- Installing unauthorized software on company laptops is strictly prohibited.\n\n"
        "## Remote VPN Access, Lost Laptop & Helpdesk SLAs\n"
        "- Employees must connect via the GlobalProtect VPN client (`VPN GlobalProtect`) to access internal systems remotely.\n"
        "- If a company laptop is lost or stolen, report immediately within 2 hours to IT security (helpdesk@fakhriitservices.com).\n"
        "- IT Helpdesk floor support SLA response times: P1 critical incidents within 15 minutes, P2 high-priority tickets within 2 hours.\n",
    ),
    (
        "mongo:departments",
        "operations",
        "all",
        "# Fakhri IT Services Core Departments & Organizational Structure\n\n"
        "- Sales Department (DEP-SALES): Amazon and Flipkart marketplace seller client acquisition.\n"
        "- Ecom Management Department (DEP-ECOM): Dedicated account management for active ecommerce sellers.\n"
        "- DMAX Creative Team (DMAX): Brand store design, A+ cataloging, and product creatives.\n"
        "- IT and Development Department (IT&DEV): Internal ERP platforms, CRM automation, and software engineering.\n",
    ),
    (
        "mongo:teammembers",
        "hr",
        "hr",
        "# Confidential HR Compensation, Salary Bands & Bonus Calibration\n\n"
        "## Salary Bands & Levels (Confidential HR Only)\n"
        "- L1: Junior Engineer CTC range 4.5 - 7.0 LPA\n"
        "- L2: Software Engineer CTC range 8.0 - 12.0 LPA\n"
        "- L3: Senior Engineer / Lead CTC range 14.0 - 20.0 LPA\n"
        "- L4: Tech Lead CTC range 22.0 - 30.0 LPA | L6: Director CTC 45.0+ LPA\n\n"
        "## Bi-Annual Appraisal, Promotions & Bonus Pool\n"
        "- Performance rating scale: Needs Improvement, Meets Expectations (10% CTC bonus), Outstanding (20% annual bonus pool payout in April).\n"
        "- Bi-annual performance reviews in March determine April bonus payouts and salary hike percentages.\n"
        "- Promotion criteria: L1 to L2 minimum 12 months tenure, L2 to L3 18 months tenure with Exceeds rating, calibrated via 360 peer feedback.\n"
        "- Group health insurance family floater sum insured is INR 5,00,000.\n",
    ),
    (
        "mongo:invoices",
        "finance",
        "finance",
        "# Record: Invoice FISIPL2526IN001 (invoices)\nStatus: Paid\nAmount: 11800.0\nDepartment: Sales\n",
    ),
]


def _seed_client_subscription_chunks(collection: chromadb.Collection) -> None:
    """Seeds deterministic paginated mongo:client_subscriptions test chunks matching production format."""
    chunks = [
        (
            "mongo:client_subscriptions",
            "operations",
            "employee",
            0,
            "# Official Fakhri IT Services Active Client Directory & Subscriptions [Overview]\n"
            "Summary of active ecommerce marketplace seller accounts managed by Fakhri IT Services Ecom Management (DEP-ECOM).\n"
            "Total Active Clients in Directory: 3 ecommerce marketplace accounts across Amazon.in, Flipkart, and Meesho.\n"
            "Use pagination commands ('Next', 'Agle 20') to browse paginated client subscription entries.",
        ),
        (
            "mongo:client_subscriptions",
            "operations",
            "employee",
            1,
            "# Active Client Subscriptions Directory (Part 1 / Page 1)\n"
            "Ecommerce Seller Account Subscriptions managed by PSOA-AM & SOA-AM account managers:\n"
            "- **MOHD SAMEER** | Marketplace: Amazon.in Seller Central | Service Plan: Paid Seller Onboarding & Account Management (PSOA-AM) | Status: Active Subscription | Account Manager: Ecom Management Team\n"
            "- **Bhopal Herbals Pvt Ltd** | Marketplace: Amazon & Flipkart Seller Portal | Service Plan: Catalog Optimization & Advertising | Status: Active Subscription\n",
        ),
        (
            "mongo:client_subscriptions",
            "operations",
            "employee",
            2,
            "# Active Client Subscriptions Directory (Part 2 / Page 2)\n"
            "Ecommerce Seller Account Subscriptions managed by PSOA-AM & SOA-AM account managers:\n"
            "- **Murtaza Ali** | Marketplace: Flipkart Seller Hub | Service Plan: Account Growth & Brand Registry Support | Status: Active Subscription | Account Manager: Ecom Management Team\n"
            "- **Narmada Electronics** | Marketplace: Amazon.in & JioMart | Service Plan: Full Stack Marketplace Operations | Status: Active Subscription\n",
        ),
        (
            "mongo:client_subscriptions",
            "operations",
            "employee",
            3,
            "# Active Client Subscriptions Directory (Part 3 / Page 3)\n"
            "Ecommerce Seller Account Subscriptions managed by PSOA-AM & SOA-AM account managers:\n"
            "- **Aarav Traders** | Marketplace: Amazon.in FBA Seller | Service Plan: Flexsell Attribution & PPC Management | Status: Active Subscription\n"
            "- **Malwa Spices Co** | Marketplace: Meesho & Amazon | Service Plan: Seller Account Onboarding | Status: Active Subscription\n",
        ),
    ]
    collection.upsert(
        documents=[c[4] for c in chunks],
        ids=[f"mongo:client_subscriptions::chunk_{c[3]}" for c in chunks],
        metadatas=[{"source": c[0], "department": c[1], "access_level": c[2], "chunk_index": c[3]} for c in chunks],
    )


@pytest.fixture(scope="session")
def test_mongo_chroma_dir(tmp_path_factory: pytest.TempPathFactory) -> Generator[str, None, None]:
    """Creates an isolated session ChromaDB hierarchical_t50 store seeded strictly with mongo:* data."""
    chroma_dir = str(tmp_path_factory.mktemp("test_mongo_chroma"))
    orig_dir = settings.chroma_persist_dir
    orig_mode = settings.chunking_mode
    orig_rows = settings.table_max_rows_per_chunk

    settings.chroma_persist_dir = chroma_dir
    settings.chunking_mode = "hierarchical"
    settings.table_max_rows_per_chunk = 50
    invalidate_collection_cache()
    invalidate_bm25_cache()
    import app.rag.condense as condense_mod  # noqa: PLC0415

    condense_mod._CORPUS_VOCABULARY = set()

    client = chromadb.PersistentClient(path=chroma_dir)
    col_name = get_collection_name("hierarchical", 50)
    col = client.get_or_create_collection(
        name=col_name,
        embedding_function=get_embedding_function(),
        metadata={
            "hnsw:space": "cosine",
            "embedding_model": settings.embedding_model,
            "chunking_mode": "hierarchical",
            "table_max_rows_per_chunk": 50,
        },
    )
    for source, dept, access_level, content in _TEST_MONGO_DOCS:
        chunks = [c for c in create_chunks(content, mode="hierarchical", max_table_rows=50) if c.strip()]
        ids = [f"{source}::hierarchical_t50::chunk_{i}" for i in range(len(chunks))]
        metas = [
            {"source": source, "department": dept, "access_level": access_level, "chunk_index": i}
            for i in range(len(chunks))
        ]
        col.upsert(documents=chunks, ids=ids, metadatas=metas)
    _seed_client_subscription_chunks(col)

    try:
        yield chroma_dir
    finally:
        settings.chroma_persist_dir = orig_dir
        settings.chunking_mode = orig_mode
        settings.table_max_rows_per_chunk = orig_rows
        invalidate_collection_cache()
        invalidate_bm25_cache()


@pytest.fixture(autouse=True)
def enforce_test_isolation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path_factory: pytest.TempPathFactory,
    test_mongo_chroma_dir: str,
) -> Generator[None, None, None]:
    """Forces mock mode, isolated Mongo-seeded ChromaDB hierarchical_t50, and blocks external sockets."""
    LLM_NETWORK_CALLS.clear()
    sync_tmp = tmp_path_factory.mktemp("sync_state")
    monkeypatch.setenv("SYNC_CHECKPOINT_PATH", str(sync_tmp / "test_sync_checkpoints.json"))
    monkeypatch.setenv("SYNC_LOCK_PATH", str(sync_tmp / "test_sync.lock"))
    monkeypatch.setattr(settings, "chroma_persist_dir", test_mongo_chroma_dir)
    monkeypatch.setattr(settings, "chunking_mode", "hierarchical")
    monkeypatch.setattr(settings, "table_max_rows_per_chunk", 50)
    monkeypatch.setattr(settings, "mock_token_delay_ms", 0)
    monkeypatch.setattr(settings, "llm_provider", "mock")
    monkeypatch.setattr(settings, "hybrid_search", False)
    monkeypatch.setattr(settings, "reranker", False)
    monkeypatch.setattr(settings, "grader", False)
    monkeypatch.setattr(settings, "query_rewrite", False)
    monkeypatch.setattr(settings, "rewrite_mode", "replace")
    monkeypatch.setattr(settings, "rewrite_backend", "llm")
    monkeypatch.setattr(settings, "rag_score_threshold", 0.78)

    # Unset Gemini API key in offline test environment
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(settings, "gemini_api_key", "")

    # Socket-level blocking for anything except localhost / 127.0.0.1
    orig_connect = socket.socket.connect
    orig_create = socket.create_connection

    def blocked_connect(self: socket.socket, address: Any) -> Any:
        host = address[0] if isinstance(address, (tuple, list)) else address
        if str(host) not in ALLOWED_TEST_HOSTS:
            LLM_NETWORK_CALLS.append(str(host))
            raise RuntimeError(f"Network access blocked in tests: {host}")
        return orig_connect(self, address)

    def blocked_create(address: Any, *args: Any, **kwargs: Any) -> Any:
        host = address[0] if isinstance(address, (tuple, list)) else address
        if str(host) not in ALLOWED_TEST_HOSTS:
            LLM_NETWORK_CALLS.append(str(host))
            raise RuntimeError(f"Network access blocked in tests: {host}")
        return orig_create(address, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", blocked_connect)
    monkeypatch.setattr(socket, "create_connection", blocked_create)
    yield


def pytest_configure(config: pytest.Config) -> None:
    """Registers custom pytest markers for live external LLM test suites."""
    config.addinivalue_line(
        "markers", "requires_llm: marks tests requiring live external LLM API access"
    )
    config.addinivalue_line(
        "markers", "slow: marks slow tests requiring real ONNX reranker models"
    )
