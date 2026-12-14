# Draft request to Northwestern IT (not sent)

**To:** Northwestern IT / Research Computing (and Feinberg IT, if they host Hsieh Lab systems)
**Cc:** Dr. Hsieh
**Subject:** Hosting request: Urneuro research tool (NetID sign-in, VPN-only access, PHI)

Hello,

I'm a research assistant in the Hsieh Lab. We have built Urneuro, a local research tool for SEEG electrode localisation, cortical thickness and longitudinal MRI analysis. It currently runs on a single lab computer. We would like a small number of lab members to reach it from other Northwestern machines, and we'd like to do that in an approved way.

The tool works with identifiable patient imaging and electrode data under our IRB protocol (**IRB number: ________**). We would like guidance and, if appropriate, the following:

1. **An approved place to run it.** This would be a Northwestern-managed server or VM suitable for PHI, running a Python web app (Streamlit) as a service, with storage for FreeSurfer reconstructions and electrode files. Please tell us whether Research Computing, Feinberg, or another group is the right host.
2. **An OpenID Connect application registration** for NetID sign-in with Duo:
   - redirect URI `https://<assigned hostname>/oauth2callback`;
   - scopes `openid profile email`;
   - the client ID, client secret and discovery (metadata) URL;
   - confirmation that Duo is enforced and that the ID token's `amr` claim includes `mfa` (or the `acr` value used for Duo).
3. **The GlobalProtect (VPN) address pools** we should allow, as CIDR ranges.
4. **An HTTPS hostname and certificate** (or your standard reverse-proxy setup) in front of the app.
5. **A security review**, if one is required for a PHI-handling web application.

What the app already enforces:
- VPN-only access, NetID sign-in, refusal of sign-ins without MFA, and an authorised-user list.
- 8-hour sessions and a local audit log of every sign-in and refusal.
- No external services or telemetry.

Our public patient-education website (urneuro-patients.netlify.app) is separate. It holds no patient data and only links to the clinician app.

Thank you,
Vratin Mankidy
Hsieh Lab
