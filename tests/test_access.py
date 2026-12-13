"""Clinician access rules: VPN ranges, Northwestern account, Duo (MFA) claim, session age, audit log."""
import time
from pathlib import Path

from urneuro import access as A


def P(**kw):
    return A.Policy(**kw)


def test_off_by_default_keeps_single_computer_use_working():
    p = A.Policy.from_cfg({})
    assert not p.enabled
    assert A.network_ok("203.0.113.9", p)[0]


def test_network_allows_localhost_and_listed_vpn_pools_only():
    p = P(require_network=True, allowed_networks=["10.20.0.0/16"])
    assert A.network_ok("127.0.0.1", p)[0]
    assert A.network_ok("::1", p)[0]
    assert A.network_ok("10.20.5.7", p)[0]
    ok, why = A.network_ok("203.0.113.9", p)
    assert not ok and "VPN" in why
    assert not A.network_ok(None, p)[0]
    assert not A.network_ok("not-an-ip", p)[0]


def test_network_without_ranges_only_lets_this_computer_in():
    p = P(require_network=True)
    assert A.network_ok("127.0.0.1", p)[0]
    ok, why = A.network_ok("10.20.5.7", p)
    assert not ok and "no Northwestern VPN ranges" in why
    assert not A.network_ok("127.0.0.1", P(require_network=True, allow_localhost=False))[0]


def test_user_needs_northwestern_account_and_duo():
    p = P(require_login=True)
    now = time.time()
    good = {"email": "Abc123@Northwestern.edu", "amr": ["pwd", "mfa"], "iat": now - 60}
    assert A.user_ok(good, p, now)[0]
    assert not A.user_ok({**good, "email": "someone@gmail.com"}, p, now)[0]
    ok, why = A.user_ok({**good, "amr": ["pwd"]}, p, now)
    assert not ok and "Duo" in why
    assert not A.user_ok({"amr": ["mfa"]}, p, now)[0]                       # no identity at all
    assert A.user_ok({**good, "email": "x@med.northwestern.edu"}, p, now)[0]  # subdomain


def test_acr_value_can_stand_in_for_amr():
    p = P(require_login=True, mfa_acr_values=["duo-mfa"])
    assert A.user_ok({"email": "a@northwestern.edu", "acr": "duo-mfa"}, p)[0]
    assert not A.user_ok({"email": "a@northwestern.edu", "acr": "pwd"}, p)[0]


def test_allowlist_and_session_age():
    now = time.time()
    p = P(require_login=True, allowed_users=["a@northwestern.edu"], max_session_hours=8)
    assert A.user_ok({"email": "a@northwestern.edu", "amr": ["mfa"], "iat": now}, p, now)[0]
    assert not A.user_ok({"email": "b@northwestern.edu", "amr": ["mfa"], "iat": now}, p, now)[0]
    ok, why = A.user_ok({"email": "a@northwestern.edu", "amr": ["mfa"], "iat": now - 9 * 3600}, p, now)
    assert not ok and "older" in why


def test_audit_log_appends(tmp_path: Path):
    A.log_event(tmp_path, "deny_network", "", "203.0.113.9", "not on VPN")
    A.log_event(tmp_path, "allow", "a@northwestern.edu", "10.20.5.7", "signed in")
    lines = (tmp_path / "access_log.csv").read_text().splitlines()
    assert lines[0].startswith("time_utc,event,user,client_ip,detail") and len(lines) == 3


def test_config_keys_match_policy_fields():
    import yaml
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.yaml").read_text())
    assert set(cfg["access"]) <= set(A.Policy.__dataclass_fields__)
    assert A.Policy.from_cfg(cfg).enabled is False


def test_gate_shows_vpn_screen_and_blocks(tmp_path):
    from streamlit.testing.v1 import AppTest
    script = f"""
import streamlit as st
from urneuro import access
from pathlib import Path
cfg = {{"access": {{"require_network": True, "allow_localhost": False, "allowed_networks": ["10.20.0.0/16"]}}}}
if access.gate(cfg, Path({str(tmp_path)!r})):
    st.write("CLINICIAN CONTENT")
"""
    at = AppTest.from_string(script).run()
    assert not at.exception
    assert any("Northwestern VPN" in t.value for t in at.title)
    assert not any("CLINICIAN CONTENT" in m.value for m in at.markdown)


def test_gate_asks_for_setup_when_login_on_but_no_secrets(tmp_path):
    from streamlit.testing.v1 import AppTest
    script = f"""
import streamlit as st
from urneuro import access
from pathlib import Path
cfg = {{"access": {{"require_login": True}}}}
if access.gate(cfg, Path({str(tmp_path)!r})):
    st.write("CLINICIAN CONTENT")
"""
    at = AppTest.from_string(script).run()
    assert not at.exception
    assert any("not set up" in t.value or "Sign in" in t.value for t in at.title)
    assert not any("CLINICIAN CONTENT" in m.value for m in at.markdown)
