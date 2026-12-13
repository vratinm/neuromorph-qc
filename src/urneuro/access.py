"""Access control for the clinician side: Northwestern network (VPN) + Northwestern sign-in (NetID, Duo).

What each layer does, and who supplies it:
- Network: clinician pages open only to connections from the computer itself (when allowed) or from address ranges
  listed in ``access.allowed_networks`` (the Northwestern VPN pools; Northwestern IT supplies them).
- Sign-in: Streamlit's built-in OpenID Connect login (st.login) against Northwestern's identity provider. The client
  ID, secret and metadata URL come from an application registration that Northwestern IT issues; they live in
  .streamlit/secrets.toml (git-ignored), never in the repo.
- Duo: Duo two-factor runs inside Northwestern's sign-in, so a NetID login has already passed it. The app additionally
  requires the token to say multi-factor authentication happened (``amr`` contains "mfa", or a configured ``acr``),
  and refuses the session otherwise.
- Session: sessions older than ``access.max_session_hours`` must sign in again. Every allow / deny is appended to
  review_state/access_log.csv (local).

Patient-education pages never need sign-in; they hold no patient data.
"""
from __future__ import annotations

import csv
import ipaddress
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

LOCAL_NETS = ("127.0.0.0/8", "::1/128")


@dataclass
class Policy:
    require_login: bool = False
    require_network: bool = False
    allow_localhost: bool = True
    allowed_networks: list[str] = field(default_factory=list)
    allowed_email_domains: list[str] = field(default_factory=lambda: ["northwestern.edu"])
    allowed_users: list[str] = field(default_factory=list)      # optional: only these NetID emails
    require_mfa: bool = True
    mfa_acr_values: list[str] = field(default_factory=list)     # extra acceptable "acr" values, if the IdP uses them
    max_session_hours: float = 8.0
    provider: str = "northwestern"                              # [auth.<provider>] block in secrets.toml

    @classmethod
    def from_cfg(cls, cfg: dict) -> "Policy":
        a = dict((cfg or {}).get("access") or {})
        known = {k: a[k] for k in cls.__dataclass_fields__ if k in a}
        return cls(**known)

    @property
    def enabled(self) -> bool:
        return self.require_login or self.require_network


def network_ok(ip: str | None, p: Policy) -> tuple[bool, str]:
    """Is the client address inside an allowed network? Unknown addresses are refused."""
    if not p.require_network:
        return True, "network check off"
    if not ip:
        return False, "client address unknown"
    try:
        addr = ipaddress.ip_address(ip.split("%")[0])
    except ValueError:
        return False, f"unreadable client address {ip!r}"
    nets = list(p.allowed_networks) + (list(LOCAL_NETS) if p.allow_localhost else [])
    for n in nets:
        try:
            if addr in ipaddress.ip_network(n, strict=False):
                return True, f"{addr} in {n}"
        except ValueError:
            continue
    if not p.allowed_networks:
        return False, "no Northwestern VPN ranges configured (access.allowed_networks)"
    return False, f"{addr} is not on the Northwestern VPN"


def user_ok(claims: dict[str, Any], p: Policy, now: float | None = None) -> tuple[bool, str]:
    """Check a signed-in user's token claims: Northwestern account, allowlist, MFA, session age."""
    now = time.time() if now is None else now
    email = str(claims.get("email") or claims.get("preferred_username") or claims.get("upn") or "").lower()
    if not email:
        return False, "the sign-in did not return an email or NetID"
    domain = email.rsplit("@", 1)[-1]
    if p.allowed_email_domains and not any(domain == d or domain.endswith("." + d) for d in p.allowed_email_domains):
        return False, f"{email} is not a Northwestern account"
    if p.allowed_users and email not in {u.lower() for u in p.allowed_users}:
        return False, f"{email} is not on this app's list of authorised users"
    if p.require_mfa:
        amr = claims.get("amr") or []
        amr = [amr] if isinstance(amr, str) else list(amr)
        acr = str(claims.get("acr") or "")
        if not ("mfa" in [str(x).lower() for x in amr] or (acr and acr in p.mfa_acr_values)):
            return False, "the sign-in token does not show two-factor (Duo) authentication"
    iat = claims.get("iat") or claims.get("auth_time")
    if iat and p.max_session_hours and now - float(iat) > p.max_session_hours * 3600:
        return False, f"session older than {p.max_session_hours:g} hours"
    return True, f"signed in as {email}"


def log_event(root: Path, event: str, who: str, ip: str | None, detail: str) -> None:
    """Append one line to the local access log (never sent anywhere)."""
    path = Path(root) / "access_log.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time_utc", "event", "user", "client_ip", "detail"])
        w.writerow([datetime.now(timezone.utc).isoformat(timespec="seconds"), event, who, ip or "", detail])


# ------------------------------------------------------------------------------------------- Streamlit gate

def auth_configured(provider: str) -> bool:
    """True when .streamlit/secrets.toml has an [auth] section with this provider (values not inspected)."""
    import streamlit as st
    try:
        auth = st.secrets.get("auth", {})
        return bool(auth) and (provider in auth or "client_id" in auth)
    except Exception:
        return False


def gate(cfg: dict, log_root: Path) -> bool:
    """Render the sign-in screen when needed. Returns True if the clinician page may run."""
    import streamlit as st
    p = Policy.from_cfg(cfg)
    if not p.enabled:
        return True
    ip = getattr(st.context, "ip_address", None)
    ok, why = network_ok(ip, p)
    if not ok:
        if not st.session_state.get("_access_net_logged"):
            log_event(log_root, "deny_network", "", ip, why)
            st.session_state["_access_net_logged"] = True
        _screen("Connect to the Northwestern VPN",
                "Clinician pages hold patient data and open only on the Northwestern network. Connect with "
                "GlobalProtect (Northwestern VPN), then reload this page.", why)
        return False
    if not p.require_login:
        return True
    if not hasattr(st, "login"):
        _screen("Sign-in unavailable", "This Streamlit version has no built-in sign-in; update Streamlit to 1.42 or later.", "")
        return False
    if not auth_configured(p.provider):
        _screen("Northwestern sign-in is not set up yet",
                "An administrator needs to add the Northwestern application registration to .streamlit/secrets.toml "
                "(see docs/ACCESS_SETUP.md). Until then clinician pages stay closed.", "")
        return False
    user = st.user
    if not getattr(user, "is_logged_in", False):
        _screen("Sign in with your NetID",
                "Clinician pages hold patient data. Sign in with your Northwestern NetID; Northwestern's sign-in "
                "includes Duo two-factor authentication.", "")
        if st.button("Sign in with Northwestern", type="primary", icon=":material/login:"):
            st.login(p.provider)
        return False
    claims = user.to_dict() if hasattr(user, "to_dict") else dict(user)
    ok, why = user_ok(claims, p)
    who = str(claims.get("email") or claims.get("preferred_username") or "")
    if not ok:
        log_event(log_root, "deny_user", who, ip, why)
        _screen("Access refused", f"{why[0].upper()}{why[1:]}.", "")
        st.button("Sign out", on_click=st.logout)
        return False
    if st.session_state.get("_access_ok_for") != who:
        log_event(log_root, "allow", who, ip, why)
        st.session_state["_access_ok_for"] = who
    with st.sidebar:
        st.caption(f"Signed in as {who}")
        st.button("Sign out", on_click=st.logout, key="access_signout")
    st.session_state.setdefault("reviewer", who.split("@")[0])
    return True


def _screen(title: str, text: str, detail: str) -> None:
    import streamlit as st
    st.title(title)
    st.markdown(text)
    if detail:
        st.caption(detail)
