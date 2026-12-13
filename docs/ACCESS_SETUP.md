# Clinician access: Northwestern VPN + NetID sign-in (Duo)

The clinician side of Urneuro reads identifiable patient data. These controls decide who can open those pages. The
patient-education pages ("Urneuro for Patients") are never gated and hold no patient data.

**Approval comes first.** Letting anyone other than the person at this computer reach patient data needs the approval
Northwestern / Northwestern Medicine requires for research data (IRB protocol, data-security review). These controls
are the technical half; they are not that approval.

## What is enforced

| Layer | Where it lives | What it checks |
|---|---|---|
| Network (VPN) | `access.require_network`, `access.allowed_networks` | Client address is this computer, or inside a Northwestern VPN (GlobalProtect) pool |
| Sign-in (NetID) | `access.require_login`, `.streamlit/secrets.toml` | Northwestern single sign-on through Streamlit's built-in OpenID Connect login |
| Two-factor (Duo) | Northwestern's sign-in, plus `access.require_mfa` | Duo runs inside Northwestern's sign-in; the app also refuses a token whose `amr` claim lacks `mfa` (or whose `acr` is not in `mfa_acr_values`) |
| Account | `allowed_email_domains`, `allowed_users` | `@northwestern.edu` account; optionally only listed people |
| Session | `max_session_hours` | Sign in again after 8 hours |
| Audit | `review_state/access_log.csv` | Every allow and deny, with time, user and client address (local only) |

## What to ask Northwestern IT for

1. **An OpenID Connect application registration** for "Urneuro (research tool)", with:
   - redirect URI `https://<this computer's Northwestern hostname>:8501/oauth2callback` (must match exactly);
   - scopes `openid profile email`;
   - the **client ID**, **client secret** and **discovery (metadata) URL**;
   - confirmation that Duo is enforced for this application and that the ID token carries `amr` = `mfa` (or the
     `acr` value they use for Duo, which goes in `access.mfa_acr_values`).
2. **The GlobalProtect (VPN) client address pools** that should be allowed, as CIDR ranges.
3. **A TLS certificate / hostname** for this computer if the app will be reached from other machines (sign-in
   redirects need HTTPS outside localhost).

## Turning it on

1. `pip install "Authlib>=1.3.2"` (or `pip install -e ".[access]"`).
2. Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and fill in the values from IT. The real file
   is git-ignored; never commit it.
3. In `config.local.yaml`:

   ```yaml
   access:
     require_network: true
     allowed_networks: ["<VPN pool from IT>", "<another pool>"]
     require_login: true
     allowed_users: ["netid@northwestern.edu"]   # optional
   ```
4. Only if other machines must reach the app: in `.streamlit/config.toml` change `server.address` from `127.0.0.1` to
   this computer's Northwestern address, behind HTTPS. If a reverse proxy sits in front, make sure it passes the real
   client address, or the VPN check sees only the proxy.
5. Restart the app. Clinician pages now show "Connect to the Northwestern VPN" or "Sign in with your NetID" until both
   checks pass.

## Testing without IT credentials

`tests/test_access.py` checks the rules (network ranges, Northwestern accounts, Duo claim, session age, audit log)
without any real sign-in. A real end-to-end test needs the registration from IT.
